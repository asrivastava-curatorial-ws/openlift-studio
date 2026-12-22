"""Viewer previews: CAD (STEP/IGES/BREP) and USD/Blender/Alembic files converted to .glb inside the tools'
environments. The real conversions run when OPENLIFT_PREVIEW_ENVS points at a folder holding installed
``cad`` and ``blender`` environments (e.g. <data>/envs of an install)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from openlift_worker.manifest import load_manifests
from openlift_worker.preview import CONVERTERS, PreviewError, PreviewService

from conftest import ADAPTERS

ENVS = os.environ.get("OPENLIFT_PREVIEW_ENVS", "")


class FakeEnvs:  # the part of EnvManager the preview service uses
    def __init__(self, ready: set[str]):
        self.ready = ready

    def status(self, m):
        return {"state": "installed" if m.id in self.ready else "not_installed"}

    def runtime_env(self, m, **_):
        return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


class FakePaths:
    def __init__(self, cache: Path, envs: Path):
        self.cache = cache
        self.envs = envs

    def env_python(self, backend_id: str) -> Path:
        return self.envs / backend_id / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def service(tmp_path, envs_dir: Path, ready: set[str]) -> PreviewService:
    return PreviewService(FakePaths(tmp_path / "cache", envs_dir), FakeEnvs(ready), load_manifests(), ADAPTERS)


def code_of(fn) -> int:
    with pytest.raises(PreviewError) as e:
        fn()
    return e.value.status


def test_routes_every_format_to_an_existing_tool_and_adapter():
    manifests = load_manifests()
    for ext, (backend, adapter) in CONVERTERS.items():
        assert backend in manifests, ext
        assert (ADAPTERS / f"{adapter}.py").is_file(), ext


def test_errors_are_clear(tmp_path):
    svc = service(tmp_path, tmp_path / "envs", set())
    assert code_of(lambda: svc.convert("part.step")) == 400                     # relative path
    (tmp_path / "a.glb").write_bytes(b"glTF")
    assert code_of(lambda: svc.convert(str(tmp_path / "a.glb"))) == 400         # drawn directly
    assert code_of(lambda: svc.convert(str(tmp_path / "missing.step"))) == 404
    (tmp_path / "x.step").write_text("ISO-10303-21;")
    with pytest.raises(PreviewError) as e:
        svc.convert(str(tmp_path / "x.step"))
    assert e.value.status == 409 and "Engines" in e.value.message
    assert not list((tmp_path / "cache").glob("previews/*.spec.json"))


@pytest.mark.skipif(not ENVS, reason="set OPENLIFT_PREVIEW_ENVS to a folder with installed cad and blender envs")
def test_real_conversions(tmp_path):
    envs = Path(ENVS)
    svc = service(tmp_path, envs, {"cad", "blender"})
    cad_py = str(FakePaths(tmp_path, envs).env_python("cad"))
    step = tmp_path / "box.step"
    subprocess.run([cad_py, "-c", "import sys, cadquery as cq; "
                    "cq.exporters.export(cq.Workplane().box(10, 20, 30), sys.argv[1])", str(step)], check=True)
    r = svc.convert(str(step))
    assert not r["cached"] and Path(r["path"]).read_bytes()[:4] == b"glTF"
    assert r["info"]["solids"] == 1 and sorted(r["info"]["size_mm"]) == [10.0, 20.0, 30.0]
    assert r["info"]["up"] in ("+Z", "+Y")
    assert svc.convert(str(step))["cached"]
    os.utime(step, ns=(step.stat().st_atime_ns, step.stat().st_mtime_ns + 10**9))   # edited → redone
    assert not svc.convert(str(step))["cached"]

    bad = tmp_path / "broken.step"
    bad.write_text("ISO-10303-21;\nthis is not a model\n")
    with pytest.raises(PreviewError) as e:
        svc.convert(str(bad))
    assert e.value.status == 422 and "broken.step" in e.value.message

    blender_py = str(FakePaths(tmp_path, envs).env_python("blender"))
    blend, usdz = tmp_path / "monkey.blend", tmp_path / "monkey.usdz"
    subprocess.run([blender_py, "-c", "import os, sys, bpy; bpy.ops.wm.read_factory_settings(use_empty=True); "
                    "bpy.ops.mesh.primitive_monkey_add(); bpy.ops.wm.save_as_mainfile(filepath=sys.argv[1]); "
                    "bpy.ops.wm.usd_export(filepath=sys.argv[2]); sys.stdout.flush(); os._exit(0)",
                    str(blend), str(usdz)], check=True)
    for f in (blend, usdz):
        r = svc.convert(str(f))
        assert Path(r["path"]).read_bytes()[:4] == b"glTF", f
        assert r["info"]["triangles"] >= 900 and r["info"]["up"] == "+Y", f
