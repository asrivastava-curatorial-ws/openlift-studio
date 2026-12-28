"""Unit tests for adapter code that runs inside the tool environments (no GPU, no tool env needed)."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
ADAPTERS = Path(__file__).resolve().parents[2] / "adapters"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ADAPTERS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_colmap_text_uses_plain_numbers_under_numpy2(tmp_path):
    """1.1.2 bug: points3D.txt held 'np.float64(4.30...)' (the NumPy 2 repr of a numpy scalar), which
    4DGaussians cannot parse, so video → 4D splat stopped as soon as training started."""
    c = _load("_colmap")
    cams = {1: c.Camera(1, "PINHOLE", 64, 48, np.array([50.0, 50.0, 32.0, 24.0]))}
    imgs = {1: c.Image(1, np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.1, 0.2, 0.3]), 1, "f0.jpg",
                       np.array([[10.0, 12.0]]), np.array([7], dtype=np.int64))}
    pts = c.Points(np.array([7], dtype=np.int64), np.array([[4.303106155129519, -1.5, 2.25]]),
                   np.array([[10, 20, 30]], dtype=np.uint8), np.array([0.5]), [(np.array([1]), np.array([0]))])
    c.write_model_text(tmp_path, cams, imgs, pts)
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        assert "np." not in (tmp_path / name).read_text(), name
    line = next(ln for ln in (tmp_path / "points3D.txt").read_text().splitlines() if not ln.startswith("#"))
    assert tuple(map(float, line.split()[1:4])) == (4.303106155129519, -1.5, 2.25)   # how 4DGaussians reads it
    back = c.read_points3D_text(tmp_path / "points3D.txt")
    assert back.xyz.tolist() == [[4.303106155129519, -1.5, 2.25]] and back.error.tolist() == [0.5]


def test_generated_python_never_embeds_numpy_reprs():
    """Code written for people to run (cadrille's part.py) must not contain np.float64(...): it has no
    numpy import. Every value formatted with !r in an f-string that writes code goes through float()."""
    src = (ADAPTERS / "cad_execute.py").read_text()
    reprs = re.findall(r"\{([^{}!]+)!r\}", src)
    assert reprs and all(e.startswith("float(") for e in reprs), reprs


def test_failed_tool_reports_its_own_error_line(tmp_path):
    """1.1.2 showed only 'python exited with code 1'; the job error now carries the exception line."""
    ol = _load("_ol")
    out = ["Reading camera 40/40", "Traceback (most recent call last):", '  File "train.py", line 429',
           "ValueError: could not convert string to float: 'np.float64(4.3)'"]
    assert ol.error_hint(out) == ": ValueError: could not convert string to float: 'np.float64(4.3)'"
    assert ol.error_hint(["all fine", "done"]) == ""
    # coloured output (UniRig) is cleaned, and the last exception wins
    ol._recent.extend(["\x1b[31mError found when processing x.glb\x1b[0m", "ValueError: failed to load x.glb",
                       "OSError: We couldn't connect to 'https://huggingface.co'", "done"])
    assert ol.recent_output()[0] == "Error found when processing x.glb"
    assert ol.error_hint().startswith(": OSError: We couldn't connect")
    code = tmp_path / "run_fail.py"
    code.write_text("import sys\nprint('loading')\nprint('KeyError: missing camera', file=sys.stderr)\nsys.exit(3)\n")
    with pytest.raises(SystemExit):
        ol.run([sys.executable, str(code)])
    assert "KeyError: missing camera" in ol.error_hint()


def test_git_lfs_pointer_is_recognised(tmp_path):
    """The smoke test fed UniRig its example giraffe.glb, which is a Git LFS pointer in a plain clone."""
    ol = _load("_ol")
    ptr = tmp_path / "giraffe.glb"
    ptr.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:9a94\nsize 6310044\n")
    real = tmp_path / "real.glb"
    real.write_bytes(b"glTF\x02\x00\x00\x00" + b"\x00" * 64)
    assert ol.lfs_pointer(ptr) and not ol.lfs_pointer(real) and not ol.lfs_pointer(tmp_path / "missing.glb")


def test_stage_progress_never_goes_back_with_several_bars():
    ol = _load("_ol")
    st = ol.StageProgress(0.2, 0.8)
    seen = []
    for bar in range(3):                                   # three bars, each 0 → 100 %
        for i in range(0, 11):
            pos = st.update(i / 10)
            if pos is not None:
                seen.append(pos)
    assert seen == sorted(seen) and len(seen) > 20
    assert seen[0] > 0.2 and seen[-1] < 0.8               # stays inside its stage
    assert seen[-1] > 0.75                                  # and gets close to the end


def test_cad_export_in_generators_uses_its_own_step_budget():
    """TRELLIS.2's own triangle count (`faces`) must not become the STEP budget (1.2.0 smoke test:
    a 282,658-facet STEP was written without simplification)."""
    from openlift_worker import pipelines as P
    for pid in ("image_to_mesh", "image_to_mesh_tripo", "photos_to_splat"):
        pl = P.CATALOG[pid] if isinstance(P.CATALOG, dict) else next(x for x in P.CATALOG if x.id == pid)
        prm = pl.resolve_params({"export_cad": True, "extract_mesh": True, "faces": 300_000})
        assert prm["cad_faces"] == 40_000
        cad = [s for s in pl.build({}, prm) if s.id == "cad"]
        assert len(cad) == 1 and cad[0].params["faces"] == 40_000, pid
        prm = pl.resolve_params({"export_cad": True, "extract_mesh": True, "cad_faces": 12_000})
        assert [s for s in pl.build({}, prm) if s.id == "cad"][0].params["faces"] == 12_000
    # the stand-alone tool keeps its own visible parameter
    mc = next(x for x in (P.CATALOG.values() if isinstance(P.CATALOG, dict) else P.CATALOG) if x.id == "mesh_to_cad")
    assert "cad_faces" not in [x.id for x in mc.params] and "faces" in [x.id for x in mc.params]


def test_importing_the_helpers_changes_no_environment_variable():
    """The worker sets offline mode for its jobs; a helper that sets it when imported also switched it on for
    everything else in the same process (seen in 2.7's own tests: later downloads were refused)."""
    helpers = sorted(p.stem for p in ADAPTERS.glob("_*.py"))
    code = ("import os, sys, importlib\nsys.path.insert(0, sys.argv[1])\nbefore = dict(os.environ)\n"
            "for name in sys.argv[2:]:\n"
            "    try:\n        importlib.import_module(name)\n    except ImportError:\n        pass\n"
            "print(sorted(k for k in set(before) | set(os.environ) if before.get(k) != os.environ.get(k)))")
    out = subprocess.run([sys.executable, "-B", "-c", code, str(ADAPTERS), *helpers], capture_output=True, text=True, timeout=120)
    assert out.stdout.strip().splitlines()[-1] == "[]", out.stdout + out.stderr[-500:]
