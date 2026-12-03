"""End-to-end runs of real pipelines through the job engine with real backend environments (CPU).

Opt-in: point these variables at existing environments (any venv with the backend's packages):
  OPENLIFT_IT_SFM=/path/to/python      (pycolmap, opencv, pillow, imageio-ffmpeg)
  OPENLIFT_IT_GSPLAT=/path/to/python   (torch, gsplat 1.5.3, scipy, scikit-image, trimesh, fast-simplification)
  OPENLIFT_IT_CAD=/path/to/python      (cadquery, trimesh, xatlas, coacd, networkx, fast-simplification)
  OPENLIFT_IT_BLENDER=/path/to/python  (bpy 4.2)             [optional]
  OPENLIFT_IT_IW3=/path/to/python + OPENLIFT_IT_NUNIF=/path/to/nunif checkout   [optional]
  OPENLIFT_IT_PHOTOS=/path/to/overlapping/photos
GPU kernels are replaced by gsplat's PyTorch reference code (OPENLIFT_REFERENCE_RASTERIZER=1)
and images are downscaled, so this checks plumbing, data formats and outputs, not speed.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from openlift_worker.server import build_context

from conftest import ADAPTERS, make_ready_env

ENV = {k: os.environ.get(f"OPENLIFT_IT_{k.upper()}") for k in ("sfm", "gsplat", "cad", "blender", "iw3")}
PHOTOS = os.environ.get("OPENLIFT_IT_PHOTOS")
pytestmark = pytest.mark.skipif(not (ENV["sfm"] and ENV["gsplat"] and ENV["cad"] and PHOTOS),
                                reason="integration environments not configured")


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    os.environ["OPENLIFT_REFERENCE_RASTERIZER"] = "1"
    os.environ["OPENLIFT_TEST_DOWNSCALE"] = "32"
    os.environ["OPENLIFT_FORCE_CPU"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    c = build_context(tmp_path_factory.mktemp("it") / "data", ADAPTERS, "it", uv=shutil.which("uv"))
    for bid, py in ENV.items():
        if py:
            make_ready_env(c.paths, c.envs, c.manifests[bid], python=py)
    return c


def glb_nodes(path: Path) -> list[str]:
    with open(path, "rb") as f:
        f.read(12)
        n, _ = struct.unpack("<II", f.read(8))
        return [x.get("name") for x in json.loads(f.read(n)).get("nodes", [])]


def test_photos_to_splat_mesh_cad_and_game_package(ctx):
    params = {"quality": "preview", "iterations": 300, "strategy": "default", "sh_degree": 1, "extract_mesh": True,
              "mesh_detail": "coarse", "export_cad": True, "target_size_mm": 2000, "game_ready": True,
              "game_engine": "unity", "real_size_m": 2.0, "max_triangles": 3000, "fbx": bool(ENV["blender"])}
    if not ENV["blender"]:
        params["fbx"] = False
    else:
        make_ready_env(ctx.paths, ctx.envs, ctx.manifests["blender"], python=ENV["blender"])
    job = ctx.engine.submit_pipeline("photos_to_splat", {"media": [PHOTOS]}, params)
    job = ctx.engine.wait(job.id, timeout=3600)
    assert job.status == "succeeded", job.error + "\n" + ctx.engine.read_log(job.id, 60)
    kinds = {a["kind"] for a in job.artifacts}
    assert {"splat", "mesh", "cad", "folder"} <= kinds
    steps = {s.id: s for s in job.steps}
    assert steps["solve"].metrics["registered_images"] >= 3
    assert steps["train"].metrics["psnr_train_views"] > 10
    splat = Path(job.outputs["splat_path"])
    assert splat.read_bytes().startswith(b"ply\nformat binary_little_endian")
    assert Path(job.outputs["step_path"]).read_text(errors="ignore").startswith("ISO-10303-21")
    nodes = glb_nodes(Path(job.outputs["glb_path"]))
    assert nodes[0].endswith("_LOD0") and len(nodes) == 3
    # colours survive splat → mesh (GLB with material + COLOR_0) → coloured STEP and baked game textures
    report = next(a for a in job.artifacts if a["label"] == "CAD report")
    assert json.loads(Path(report["path"]).read_text()).get("colored_faces", 0) > 0
    tex = sorted(Path(job.outputs["glb_path"]).parent.glob("textures/*_LOD1_basecolor.png"))
    assert tex, "LOD1 texture missing"
    probe = ("import sys; from PIL import Image, ImageStat; "
             "print(max(ImageStat.Stat(Image.open(sys.argv[1]).convert('RGB')).stddev))")
    spread = float(subprocess.run([ENV["cad"], "-c", probe, str(tex[0])], capture_output=True, text=True, check=True).stdout)
    assert spread > 4, f"baked texture is a flat colour (std {spread:.1f})"
    if ENV["blender"]:
        assert Path(job.outputs["fbx_path"]).stat().st_size > 10_000


def test_mesh_to_cad_closed_solid(ctx, tmp_path):
    py = ENV["cad"]
    box = tmp_path / "box.glb"
    subprocess.run([py, "-c", f"import trimesh; trimesh.creation.box(extents=[0.3,0.2,0.1]).export(r'{box}')"], check=True)
    job = ctx.engine.submit_pipeline("mesh_to_cad", {"mesh": str(box)}, {"target_size_mm": 300})
    job = ctx.engine.wait(job.id, timeout=600)
    assert job.status == "succeeded", job.error
    st = job.steps[0].metrics
    assert st["step_kind"] == "solid" and st["watertight"] is True
    assert max(st["size"]) == pytest.approx(300, rel=1e-3)


@pytest.mark.skipif(not (ENV["iw3"] and os.environ.get("OPENLIFT_IT_NUNIF") and os.environ.get("OPENLIFT_IT_VIDEO")),
                    reason="iw3 integration env not configured")
def test_stereo_video_cpu(ctx):
    src = ctx.paths.backend_src("iw3")
    src.mkdir(parents=True, exist_ok=True)
    if not (src / "nunif").exists():
        os.symlink(os.environ["OPENLIFT_IT_NUNIF"], src / "nunif")
    pre = os.environ.get("OPENLIFT_IT_NUNIF_HOME")
    if pre and not (ctx.paths.nunif_home / "iw3").exists():
        os.symlink(Path(pre) / "iw3", ctx.paths.nunif_home / "iw3")
    m = ctx.manifests["iw3"]
    for mid in ("iw3-stereo", "iw3-zoed-n"):
        ctx.models.download(m, m.model(mid), __import__("openlift_worker.envs", fromlist=["Reporter"]).Reporter())
    job = ctx.engine.submit_pipeline("stereo", {"media": [os.environ["OPENLIFT_IT_VIDEO"]]},
                                     {"depth_model": "ZoeD_N", "max_fps": 10, "output_format": "half_sbs"})
    job = ctx.engine.wait(job.id, timeout=3600)
    assert job.status == "succeeded", job.error + "\n" + ctx.engine.read_log(job.id, 40)
    vids = [a for a in job.artifacts if a["kind"] == "video"]
    assert vids and Path(vids[0]["path"]).stat().st_size > 1000
