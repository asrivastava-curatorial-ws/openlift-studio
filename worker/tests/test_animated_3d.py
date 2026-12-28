"""Video → animated 3D (2.7.2): ActionMeshV2 driven unmodified, the turn between its Y-up splats and OpenLift's −Y-up
ones, and the tools around it (Video → animated 3D, Text → animated 3D, Cut a subject out of a video).

Runs of ActionMeshV2's own code with tiny random weights need OPENLIFT_TEST_SHAPES_PY (a Python with the triposg
engine's packages, plus tensordict and fast-simplification) and the pinned sources in .upstream/.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "worker"))
import actionmesh_animate as A  # noqa: E402
import _ol  # noqa: E402
from llm_helpers import messages_of, metrics_of, outputs_of  # noqa: E402
from openlift_worker.manifest import load_manifests  # noqa: E402
from openlift_worker.pipelines import CATALOG, StepError, glb_animated  # noqa: E402

SHAPES = os.environ.get("OPENLIFT_TEST_SHAPES_PY")
SRC = Path(os.environ.get("OPENLIFT_UPSTREAM", ROOT / ".upstream")).resolve()
MAKE = Path(__file__).parent / "diffusion"


# ----------------------------------------------------------------------------- splats: Y up ↔ −Y up
C0, C1 = 0.28209479177387814, 0.4886025119029199
C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
      1.445305721320277, -0.5900435899266435)


def colour(sh0, shn, d):
    """3DGS's own eval_sh (degree 3) of one Gaussian in the directions d [M, 3]."""
    x, y, z = d[:, 0:1], d[:, 1:2], d[:, 2:3]
    c = C0 * sh0[None] - C1 * y * shn[0] + C1 * z * shn[1] - C1 * x * shn[2]
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    c = (c + C2[0] * xy * shn[3] + C2[1] * yz * shn[4] + C2[2] * (2 * zz - xx - yy) * shn[5] + C2[3] * xz * shn[6]
         + C2[4] * (xx - yy) * shn[7])
    return (c + C3[0] * y * (3 * xx - yy) * shn[8] + C3[1] * xy * z * shn[9] + C3[2] * y * (4 * zz - xx - yy) * shn[10]
            + C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * shn[11] + C3[4] * x * (4 * zz - xx - yy) * shn[12]
            + C3[5] * z * (xx - yy) * shn[13] + C3[6] * x * (xx - 3 * yy) * shn[14])


def rotation(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def splat(path: Path, n: int = 50, seed: int = 0) -> dict:
    r = np.random.default_rng(seed)
    g = {"means": r.normal(size=(n, 3)).astype(np.float32), "scales": r.normal(size=(n, 3)).astype(np.float32),
         "quats": r.normal(size=(n, 4)).astype(np.float32), "opacities": r.normal(size=n).astype(np.float32),
         "sh0": r.normal(size=(n, 3)).astype(np.float32), "shN": r.normal(size=(n, 15, 3)).astype(np.float32)}
    _ol.write_ply_gaussians(path, g["means"], g["scales"], g["quats"], g["opacities"], g["sh0"], g["shN"])
    return g


def test_a_splat_turned_upside_down_looks_the_same_from_every_side(tmp_path):
    """The turn by 180° about X moves every Gaussian, turns it, and keeps its colour in every direction it is seen from."""
    g = splat(tmp_path / "a.ply")
    assert A.flip_splat(tmp_path / "a.ply", tmp_path / "b.ply") == 50
    t = _ol.read_ply_gaussians(tmp_path / "b.ply")
    turn = np.diag([1.0, -1.0, -1.0])
    assert np.allclose(t["means"], g["means"] @ turn, atol=1e-6)
    assert np.allclose(t["scales"], g["scales"]) and np.allclose(t["opacities"], g["opacities"]) and np.allclose(t["sh0"], g["sh0"])
    d = np.random.default_rng(1).normal(size=(64, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    for i in range(0, 50, 7):
        assert np.allclose(rotation(t["quats"][i]), turn @ rotation(g["quats"][i]), atol=1e-5)
        seen = colour(g["sh0"][i], g["shN"][i], d)
        assert np.allclose(colour(t["sh0"][i], t["shN"][i], d @ turn), seen, atol=1e-4), "seen from the turned direction"
    A.flip_splat(tmp_path / "b.ply", tmp_path / "c.ply")
    back = _ol.read_ply_gaussians(tmp_path / "c.ply")
    assert np.allclose(back["means"], g["means"]) and np.allclose(back["shN"], g["shN"])
    assert np.allclose(np.abs(np.sum(back["quats"] * g["quats"], 1)), np.linalg.norm(g["quats"], axis=1) ** 2, rtol=1e-5)


def test_a_splat_without_view_dependent_colour(tmp_path):
    n = 5
    _ol.write_ply_gaussians(tmp_path / "a.ply", np.ones((n, 3), np.float32), np.zeros((n, 3), np.float32),
                            np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32), np.zeros(n, np.float32), np.ones((n, 3), np.float32))
    A.flip_splat(tmp_path / "a.ply", tmp_path / "a.ply")
    t = _ol.read_ply_gaussians(tmp_path / "a.ply")
    assert t["shN"].shape == (n, 0, 3) and np.allclose(t["means"], [[1, -1, -1]] * n)
    assert _ol.is_splat_ply(tmp_path / "a.ply")


def test_frame_rates():
    assert A.target_rate("auto", 59.94) == 30 and A.target_rate(None, 24) == 24 and A.target_rate("12", 30) == 12
    assert A.target_rate("30", 24) == 24, "never more frames than the video has"


# ----------------------------------------------------------------------------- the tools
def build(pid, inputs=None, **params):
    p = CATALOG[pid]
    rp = p.resolve_params(params)
    if p._validate:
        p._validate(inputs or {}, rp)
    return p._build(inputs or {}, rp)


def test_video_to_animated_3d_steps(tmp_path):
    video = str(tmp_path / "dog.mp4")
    plain = build("video_to_animated_3d", {"video": video})
    assert [(s.backend, s.adapter) for s in plain] == [("actionmesh", "actionmesh_animate")]
    assert plain[0].models == ["actionmesh-mesh", "dinov2-large", "triposg", "rmbg14"] and not plain[0].params
    named = build("video_to_animated_3d", {"video": video}, pick="the brown dog")
    assert [s.adapter for s in named] == ["video_cutout", "actionmesh_animate"]
    assert named[0].models == ["grounding-dino", "sam2"] and named[0].params == {"previews": False, "max_seconds": 60}
    painted = build("video_to_animated_3d", {"video": video}, colours="trellis2")
    assert [s.adapter for s in painted] == ["video_cutout", "triposg_mesh", "trellis2_texture", "actionmesh_animate"]
    assert painted[0].models == [] and painted[-1].params == {"animate_made": True}
    assert painted[1].params["tsg_faces"] == 100_000
    own = build("video_to_animated_3d", {"video": video, "asset": str(tmp_path / "fox.glb")}, colours="trellis2")
    assert [s.adapter for s in own] == ["actionmesh_animate"], "your own model keeps its own colours"
    splats = build("video_to_animated_3d", {"video": video}, representation="gaussians", colours="trellis2")
    assert [s.adapter for s in splats] == ["actionmesh_animate"]
    assert splats[0].models == ["actionmesh-gaussians", "dinov2-large", "triposplat-animate", "rmbg14"]
    req = CATALOG["video_to_animated_3d"]._requirements({"video": video}, CATALOG["video_to_animated_3d"].resolve_params({"pick": "x"}))
    assert req == [("diffusion", ["grounding-dino", "sam2"]), ("actionmesh", ["actionmesh-mesh", "dinov2-large", "triposg", "rmbg14"])]


def test_video_to_animated_3d_checks_your_model(tmp_path):
    ply = tmp_path / "camel.ply"
    splat(ply, 3)
    build("video_to_animated_3d", {"video": "v.mp4", "asset": str(ply)}, representation="gaussians")
    with pytest.raises(StepError, match="choose ‘Animated Gaussian splat’"):
        build("video_to_animated_3d", {"video": "v.mp4", "asset": str(ply)})
    with pytest.raises(StepError, match="3DGS splat as a .ply"):
        build("video_to_animated_3d", {"video": "v.mp4", "asset": str(tmp_path / "fox.glb")}, representation="gaussians")
    with pytest.raises(StepError, match="GLB or OBJ"):
        build("video_to_animated_3d", {"video": "v.mp4", "asset": str(tmp_path / "rig.fbx")})
    build("video_to_animated_3d", {"video": "v.mp4", "asset": str(tmp_path / "scan.stl")})


def test_text_to_animated_3d_steps(tmp_path):
    with pytest.raises(StepError):
        build("text_to_animated_3d")
    s = build("text_to_animated_3d", prompt="a red fox sits up and stretches")
    assert [x.adapter for x in s] == ["image_generate", "video_generate", "actionmesh_animate"]
    assert s[0].params["for_3d"] == "object" and s[0].params["ratio"] == "1:1" and s[0].params["as_first_frame"]
    assert s[1].params["ratio"] == "1:1" and "camera does not move" in s[1].params["add_to_prompt"]
    assert s[1].models == ["safety-check", "fastwan22-5b"]
    figure = build("text_to_animated_3d", prompt="a knight waves", subject="figure", colours="trellis2", model="hunyuan")
    assert figure[0].params["for_3d"] == "figure" and figure[1].models == ["safety-check", "hunyuan15-i2v"]
    assert [x.adapter for x in figure[2:]] == ["triposg_mesh", "trellis2_texture", "actionmesh_animate"]
    given = build("text_to_animated_3d", {"image": str(tmp_path / "toy.png")})
    assert [x.adapter for x in given] == ["video_generate", "actionmesh_animate"], "your picture is the first frame"
    improved = build("text_to_animated_3d", prompt="a crab dances", enhance=True)
    assert improved[0].adapter == "enhance_prompt"


def test_cutout_video_steps():
    with pytest.raises(StepError, match="Name what to follow"):
        build("cutout_video", {"video": "v.mp4"})
    s = build("cutout_video", {"video": "v.mp4"}, pick="the kite")
    assert [(x.backend, x.adapter, x.models) for x in s] == [("diffusion", "video_cutout", ["grounding-dino", "sam2"])]


def glb(path: Path, gltf: dict) -> Path:
    data = json.dumps(gltf).encode()
    data += b" " * (-len(data) % 4)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 20 + len(data)) + struct.pack("<I", len(data)) + b"JSON" + data)
    return path


def test_an_animated_glb_is_packaged_as_it_is(tmp_path):
    moving = glb(tmp_path / "animated.glb", {"asset": {"version": "2.0"}, "animations": [{"channels": [], "samplers": []}]})
    still = glb(tmp_path / "still.glb", {"asset": {"version": "2.0"}})
    assert glb_animated(moving) and not glb_animated(still) and not glb_animated(tmp_path / "missing.glb")
    p = CATALOG["exhibit_package"]
    params = p.resolve_params({"prepare": True})
    assert [s.adapter for s in p._build({"model": str(moving)}, params)] == ["exhibit_package"]
    assert [s.adapter for s in p._build({"model": str(still)}, params)] == ["scan_optimise", "exhibit_package"]


def test_the_engine_shares_triposgs_downloads():
    m = load_manifests()
    am, tsg = m["actionmesh"], m["triposg"]
    assert am.base == "triposg" and am.non_commercial and am.requires_gpu
    ids = {x.id: x for x in am.models}
    same = ("kind", "repo", "revision", "allow_patterns", "ignore_patterns", "url", "size_gb", "license")
    for shared in ("triposg", "rmbg14"):
        mine, theirs = ids[shared].model_dump(), next(x for x in tsg.models if x.id == shared).model_dump()
        assert {k: mine.get(k) for k in same} == {k: theirs.get(k) for k in same}, f"{shared} is the same download as triposg's"
    assert ids["actionmesh-mesh"].required and not ids["actionmesh-gaussians"].default
    assert ids["actionmesh-mesh"].revision == ids["actionmesh-gaussians"].revision == "d0f256c0a93793548ccaf161bd32991d4a3b49fc"
    pip = [s for s in am.steps if s.type == "pip"]
    assert "tensordict==0.7.2" in pip[0].packages, "imported by ActionMeshV2's pipeline for meshes too"
    gs = next(s for s in am.steps if "gsplat==1.5.3" in (s.packages or []))
    assert gs.optional and gs.needs_cuda_toolkit
    assert {s.dest for s in am.steps if s.type == "git"} == {"ActionMeshV2", "TripoSplat", "TripoSplat-Training"}


# ----------------------------------------------------------------------------- ActionMeshV2's own code, tiny weights
@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    if not SHAPES:
        pytest.skip("set OPENLIFT_TEST_SHAPES_PY to a Python with the triposg engine's packages")
    for name in ("ActionMeshV2", "TripoSG"):
        if not (SRC / name).exists():
            pytest.skip(f"{SRC / name} is missing (scripts/fetch_upstream.sh)")
    given = os.environ.get("OPENLIFT_TEST_TINY")
    out = Path(given) if given else tmp_path_factory.mktemp("tiny")
    if not (out / "actionmesh").exists():
        r = subprocess.run([SHAPES, "-W", "ignore", str(MAKE / "make_tiny_actionmesh.py"), str(out), str(SRC / "ActionMeshV2"),
                            str(SRC / "TripoSG")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-3000:]
    return out


@pytest.fixture
def animate(tiny, tmp_path):
    def go(params, inputs, outputs=None, *, ok=True, shim=None, src=SRC, job="job"):
        d = tmp_path / job
        step = d / "steps" / "animate"
        step.mkdir(parents=True, exist_ok=True)
        models = {"actionmesh-mesh": str(tiny / "actionmesh"), "actionmesh-gaussians": str(tiny / "actionmesh"),
                  "dinov2-large": str(tiny / "dinov2"), "triposg": str(tiny / "triposg-vae"),
                  "triposplat-animate": str(tiny / "triposplat"), "rmbg14": str(tiny / "no-rmbg")}
        (step / "spec.json").write_text(json.dumps({"job_dir": str(d), "step_dir": str(step), "inputs": inputs,
                                                    "params": {"device": "cpu", **params}, "outputs": outputs or {},
                                                    "models": models, "pythons": {}}))
        cmd = [SHAPES, "-W", "ignore", "-u", *([str(MAKE / shim)] if shim else []), str(ROOT / "adapters/actionmesh_animate.py"),
               str(step / "spec.json")]
        r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "OPENLIFT_SRC": str(src)}, timeout=900)
        ev = [json.loads(x[5:]) for x in r.stdout.splitlines() if x.startswith("@@OL ")]
        if ok:
            assert r.returncode == 0, f"{messages_of(ev, 'error')}\n{r.stdout[-800:]}\n{r.stderr[-2500:]}"
        else:
            assert r.returncode == 2, f"exit {r.returncode}: {r.stderr[-2000:]}"
        return d, ev
    return go


def frames(folder: Path, n: int = 20, size: int = 160, alpha: bool = True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:size, 0:size]
    for i in range(n):
        a = np.zeros((size, size, 4), np.uint8) if alpha else np.full((size, size, 4), 255, np.uint8)
        r = size / 4 + size / 16 * np.sin(i / 3)
        a[((x - size / 2) / r) ** 2 + ((y - size / 2) / (size / 3)) ** 2 < 1] = (180, 60, 40, 255)
        Image.fromarray(a, "RGBA").save(folder / f"frame_{i}.png")
    return folder


def gltf_of(path: Path) -> dict:
    b = Path(path).read_bytes()
    return json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])


def blob(path: Path, **export) -> Path:
    r = subprocess.run([SHAPES, "-c", "import sys, trimesh, numpy as np\nfrom PIL import Image\n"
                        "m = trimesh.creation.icosphere(3)\nm.apply_scale([0.6, 0.8, 0.5])\n"
                        "if sys.argv[2] == 'textured':\n"
                        "    m.visual = trimesh.visual.TextureVisuals(uv=np.random.rand(len(m.vertices), 2), material="
                        "trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new('RGB', (32, 32), (200, 100, 30))))\n"
                        "    s = trimesh.Scene(); s.add_geometry(m, transform=trimesh.transformations.rotation_matrix(0.5, [0, 1, 0]))\n"
                        "    s.export(sys.argv[1], extension_webp=True)\n"
                        "else:\n    m.export(sys.argv[1])", str(path), export.get("kind", "plain")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return path


def test_your_own_model_follows_the_frames(animate, tmp_path):
    d, ev = animate({"seed": 1, "folder_fps": 24}, {"video": str(frames(tmp_path / "frames")), "asset": str(blob(tmp_path / "blob.glb"))})
    out = outputs_of(ev)
    g = gltf_of(out["animated_glb"])
    assert len(g["skins"]) == 1 and len(g["animations"]) == 1
    keys = g["accessors"][g["animations"][0]["samplers"][0]["input"]]
    assert keys["count"] == 20 and abs(keys["max"][0] - 19 / 24) < 1e-4, "one key per frame, at 24 frames per second"
    arts = {Path(e["path"]).name: e for e in ev if e["type"] == "artifact"}
    assert arts["animated.glb"]["animated"] and "skin of" in arts["animated.glb"]["label"]
    assert "model_at_rest.glb" not in arts, "your own model is not written again"
    assert {"frames_prepared.png", "nodes.npz"} <= set(arts)
    assert metrics_of(ev)["frames"] == 20
    steps = [e["message"] for e in ev if e["type"] == "progress"]
    assert "Generating the motion" in steps and "Motion: frame 20 of 20" in steps and steps[-1] == "20 frames animated"


def test_a_video_and_an_openlift_glb(animate, tmp_path):
    """A video on white (RMBG-1.4's stand-in), a GLB as OpenLift's texturing writes it (WebP, a turned node), one
    morph target per frame, from 0.2 s for 1.2 s at 24 frames per second."""
    video = tmp_path / "blob.mp4"
    film = frames(tmp_path / "white", 45, 240, alpha=False)
    r = subprocess.run([SHAPES, "-c", "import imageio_ffmpeg, subprocess, sys\n"
                        "subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-framerate', '30', '-i', "
                        "sys.argv[1] + '/frame_%d.png', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', sys.argv[2]], check=True)",
                        str(film), str(video)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    own = blob(tmp_path / "openlift.glb", kind="textured")
    assert gltf_of(own)["extensionsRequired"] == ["EXT_texture_webp"]
    d, ev = animate({"glb_format": "morph", "start": 0.2, "seconds": 1.2, "rate": "24"}, {"video": str(video), "asset": str(own)},
                    shim="plain_background.py")
    assert metrics_of(ev)["frames"] == 29 and metrics_of(ev)["frame rate"] == "24 fps"
    g = gltf_of(outputs_of(ev)["animated_glb"])
    assert len(g["meshes"][0]["primitives"][0]["targets"]) == 29 and not g.get("extensionsRequired")
    assert [i["mimeType"] for i in g["images"]] == ["image/png"], "the texture is kept"
    assert (d / "steps" / "animate" / "openlift-for-actionmesh.glb").exists()
    assert not messages_of(ev, "warning"), "a WebP texture needs no warning"


def test_the_model_an_earlier_step_made(animate, tmp_path):
    stl = tmp_path / "capsule.stl"
    r = subprocess.run([SHAPES, "-c", "import sys, trimesh; trimesh.creation.capsule(height=1.0, radius=0.3).export(sys.argv[1])", str(stl)])
    assert r.returncode == 0
    d, ev = animate({"animate_made": True}, {}, {"frames_dir": str(frames(tmp_path / "cut")), "fps": 12.0, "mesh_path": str(stl)})
    assert metrics_of(ev)["frame rate"] == "12 fps" and Path(outputs_of(ev)["animated_glb"]).exists()


def test_what_actionmesh_cannot_use(animate, tmp_path):
    few = str(frames(tmp_path / "few", 9))
    _, ev = animate({}, {"video": few, "asset": str(blob(tmp_path / "a.glb"))}, ok=False, job="few")
    assert "at least 16 frames; 9 were read" in messages_of(ev, "error")[0]
    many = str(frames(tmp_path / "many"))
    draco = glb(tmp_path / "draco.glb", {"asset": {"version": "2.0"}, "extensionsUsed": ["KHR_draco_mesh_compression"],
                                         "extensionsRequired": ["KHR_draco_mesh_compression"], "meshes": [{"primitives": [{}]}]})
    _, ev = animate({}, {"video": many, "asset": str(draco)}, ok=False, job="draco")
    assert "compressed (Draco or meshopt)" in messages_of(ev, "error")[0]
    (tmp_path / "rig.fbx").write_bytes(b"Kaydara FBX Binary")
    _, ev = animate({}, {"video": many, "asset": str(tmp_path / "rig.fbx")}, ok=False, job="fbx")
    assert "export the model as GLB or OBJ" in messages_of(ev, "error")[0]
    ply = tmp_path / "s.ply"
    splat(ply, 4)
    _, ev = animate({}, {"video": many, "asset": str(ply)}, ok=False, job="splat")
    assert "is a Gaussian splat" in messages_of(ev, "error")[0]


FAKE = '''
import json, os, shutil
from pathlib import Path
CALLS = Path(os.environ["FAKE_CALLS"])
class ActionMeshV2:
    @classmethod
    def from_pretrained(cls, weights, **k):
        CALLS.write_text(json.dumps({"weights": weights, **{x: str(v) for x, v in k.items()}}))
        return cls()
    def load_models(self, generate=False, couple=False):
        pass
    def animate(self, frames, asset=None):
        return Splats(asset, len(frames))
class Splats:
    def __init__(self, asset, n):
        self.asset, self.n = asset, n
    def save(self, output_dir):
        os.makedirs(os.path.join(output_dir, "gaussians"))
        for t in range(3):
            shutil.copy(self.asset, os.path.join(output_dir, "gaussians", f"frame_{t:03d}.ply"))
'''


def test_animated_splats_are_turned_both_ways(animate, tmp_path):
    """OpenLift's splat (−Y up) reaches ActionMeshV2 Y-up, its frames come back −Y up and play as a sequence. The
    library is a stand-in here: its splats need gsplat, which builds only with CUDA."""
    src = tmp_path / "src"
    for name in ("TripoSplat", "TripoSplat-Training", "TripoSG"):
        (src / name).mkdir(parents=True)
    (src / "TripoSplat" / "gsplat").mkdir()
    (src / "TripoSplat" / "gsplat" / "__init__.py").write_text("")
    pkg = src / "ActionMeshV2" / "actionmeshv2"
    (pkg / "models").mkdir(parents=True)
    (pkg / "pipeline.py").write_text(FAKE + "tqdm = None\n")
    (pkg / "models" / "flow.py").write_text("tqdm = None\n")
    real = (SRC / "ActionMeshV2" / "actionmeshv2" / "video.py").read_text()
    (pkg / "video.py").write_text(real.replace("from actionmeshv2.models.layers import fetch_weights", "fetch_weights = None"))
    os.environ["FAKE_CALLS"] = str(tmp_path / "calls.json")
    camel = tmp_path / "camel.ply"
    g = splat(camel, 30)
    d, ev = animate({"representation": "gaussians"}, {"video": str(frames(tmp_path / "f")), "asset": str(camel)}, src=src)
    calls = json.loads((tmp_path / "calls.json").read_text())
    assert calls["representation"] == "gaussians" and calls["triposplat"].endswith("triposplat")
    seq = Path(outputs_of(ev)["sequence_json"])
    s = json.loads(seq.read_text())
    assert s == {"format": "openlift-4dgs-sequence/1", "frames": ["frame_000.ply", "frame_001.ply", "frame_002.ply"],
                 "fps": 24.0, "up": "-Y", "source": "ActionMeshV2"}
    back = _ol.read_ply_gaussians(seq.parent / "frame_002.ply")
    assert np.allclose(back["means"], g["means"], atol=1e-6) and np.allclose(back["shN"], g["shN"], atol=1e-6)
    sent = _ol.read_ply_gaussians(d / "steps" / "animate" / "camel-y-up.ply")
    assert np.allclose(sent["means"], g["means"] * [1, -1, -1], atol=1e-6), "ActionMeshV2 is given a Y-up splat"
    kinds = {e["kind"]: e for e in ev if e["type"] == "artifact"}
    assert kinds["splat4d"]["frames"] == 3 and kinds["splat4d"]["up"] == "-Y" and kinds["splat"]["up"] == "-Y"
    d, ev = animate({"representation": "gaussians", "splat_up": "+Y"}, {"video": str(frames(tmp_path / "f")), "asset": str(camel)},
                    src=src, job="y-up")
    assert not (d / "steps" / "animate" / "camel-y-up.ply").exists(), "a Y-up splat goes as it is"
    out = _ol.read_ply_gaussians(Path(outputs_of(ev)["sequence_json"]).parent / "frame_000.ply")
    assert np.allclose(out["means"], g["means"] * [1, -1, -1], atol=1e-6), "and comes back −Y up"
    _, ev = animate({"representation": "gaussians", "splat_up": "+Z"}, {"video": str(frames(tmp_path / "f")), "asset": str(camel)},
                    src=src, job="z-up", ok=False)
    assert "has +Z up" in messages_of(ev, "error")[0]


def test_animated_splats_need_gsplat(animate, tmp_path):
    src = tmp_path / "src"
    for name in ("TripoSplat", "TripoSplat-Training", "ActionMeshV2"):
        (src / name).mkdir(parents=True)
    _, ev = animate({"representation": "gaussians"}, {"video": str(frames(tmp_path / "f"))}, src=src, ok=False)
    assert "need gsplat" in messages_of(ev, "error")[0]
