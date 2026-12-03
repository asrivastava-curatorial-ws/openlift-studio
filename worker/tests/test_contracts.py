"""Contract tests: the upstream APIs our adapters call must exist, with the arguments we pass,
at exactly the pinned commits. They read upstream source code (no GPU, no weights needed).

Fetch the sources with ``scripts/fetch_upstream.sh`` (or set OPENLIFT_UPSTREAM to a folder
that holds the pinned checkouts).
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from openlift_worker.manifest import load_manifests

from conftest import ROOT

UP = Path(os.environ.get("OPENLIFT_UPSTREAM", ROOT / ".upstream"))
MANIFESTS = load_manifests()


def repo(name: str) -> Path:
    d = UP / name
    if not d.exists():
        pytest.skip(f"upstream checkout {d} not available (run scripts/fetch_upstream.sh)")
    return d


def pinned(backend: str, dest: str) -> str:
    for st in MANIFESTS[backend].steps:
        if st.type == "git" and st.dest == dest:
            return st.rev
    raise KeyError(dest)


def check_commit(path: Path, rev: str) -> None:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True).stdout.strip()
    assert head == rev, f"{path.name} checkout is {head[:10]}, manifest pins {rev[:10]}"


def find_def(path: Path, name: str, cls: str | None = None) -> ast.FunctionDef:
    tree = ast.parse(path.read_text())
    scope = tree.body
    if cls:
        node = next((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls), None)
        assert node is not None, f"class {cls} not found in {path}"
        scope = node.body
    for n in scope:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
            return n
    raise AssertionError(f"{cls + '.' if cls else ''}{name} not found in {path}")


def params(fn: ast.FunctionDef) -> list[str]:
    a = fn.args
    return [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]


def has_params(path, name, wanted, cls=None):
    got = params(find_def(path, name, cls))
    missing = [w for w in wanted if w not in got]
    assert not missing, f"{cls + '.' if cls else ''}{name} lacks {missing} (has {got})"


# ---------------------------------------------------------------------------- TRELLIS.2
def test_trellis2_api():
    r = repo("TRELLIS.2")
    check_commit(r, pinned("trellis2", "TRELLIS.2"))
    pipe = r / "trellis2/pipelines/trellis2_image_to_3d.py"
    has_params(pipe, "run", ["image", "seed", "preprocess_image", "pipeline_type"], cls="Trellis2ImageTo3DPipeline")
    has_params(pipe, "preprocess_image", ["input"], cls="Trellis2ImageTo3DPipeline")
    assert "self.low_vram = low_vram" in pipe.read_text()
    has_params(r / "trellis2/pipelines/rembg/BiRefNet.py", "__init__", ["model_name"], cls="BiRefNet")
    assert re.search(r"^from tqdm import tqdm", (r / "trellis2/pipelines/samplers/flow_euler.py").read_text(), re.M)
    has_params(r / "o-voxel/o_voxel/postprocess.py", "to_glb",
               ["vertices", "faces", "attr_volume", "coords", "attr_layout", "voxel_size", "aabb", "decimation_target",
                "texture_size", "remesh", "remesh_band", "remesh_project", "verbose"])
    has_params(r / "trellis2/pipelines/trellis2_texturing.py", "run",
               ["mesh", "image", "seed", "resolution", "texture_size"], cls="Trellis2TexturingPipeline")
    assert "simplify" in [n.name for n in ast.walk(ast.parse((r / "trellis2/representations/mesh/base.py").read_text()))
                          if isinstance(n, ast.FunctionDef)]


# ---------------------------------------------------------------------------- TripoSplat / TripoSG
def test_triposplat_api():
    r = repo("TripoSplat")
    check_commit(r, pinned("triposplat", "TripoSplat"))
    f = r / "triposplat.py"
    has_params(f, "__init__", ["ckpt_path", "decoder_path", "dinov3_path", "flux2_vae_encoder_path", "rmbg_path", "device"],
               cls="TripoSplatPipeline")
    has_params(f, "run", ["image", "seed", "steps", "guidance_scale", "num_gaussians", "callback"], cls="TripoSplatPipeline")
    has_params(f, "save_ply", ["path"], cls="Gaussian")
    has_params(f, "save_splat", ["path"], cls="Gaussian")
    example = (r / "run_example.py").read_text()
    from_adapter = (ROOT / "adapters/triposplat_run.py").read_text()
    for rel in re.findall(r'"ckpts/([^"]+)"', example):
        assert rel in from_adapter, f"adapter does not load {rel}"


def test_triposg_api():
    r = repo("TripoSG")
    check_commit(r, pinned("triposg", "TripoSG"))
    has_params(r / "triposg/pipelines/pipeline_triposg.py", "__call__",
               ["image", "num_inference_steps", "guidance_scale", "generator", "callback_on_step_end"], cls="TripoSGPipeline")
    has_params(r / "scripts/inference_triposg.py", "simplify_mesh", ["mesh", "n_faces"])
    has_params(r / "scripts/image_process.py", "prepare_image", ["image_path", "bg_color", "rmbg_net"])
    assert "class BriaRMBG" in (r / "scripts/briarmbg.py").read_text()


# ---------------------------------------------------------------------------- UniRig
def test_unirig_scripts_and_checkpoints():
    r = repo("UniRig")
    check_commit(r, pinned("unirig", "UniRig"))
    for script, flags in {"generate_skeleton.sh": ["--input", "--output", "--seed"],
                          "generate_skin.sh": ["--input", "--output"], "merge.sh": ["--source", "--target", "--output"]}.items():
        text = (r / "launch/inference" / script).read_text()
        for fl in flags:
            assert f"{fl})" in text, f"{script} lacks {fl}"
    dl = (r / "src/inference/download.py").read_text()
    model = MANIFESTS["unirig"].model("unirig")
    for pattern in model.allow_patterns:
        assert pattern in dl


# ---------------------------------------------------------------------------- iw3
def test_iw3_cli_options():
    r = repo("nunif")
    check_commit(r, pinned("iw3", "nunif"))
    utils = (r / "iw3/utils.py").read_text()
    for flag in ("--input", "--output", "--gpu", "--depth-model", "--method", "--divergence", "--convergence", "--max-fps",
                 "--video-codec", "--crf", "--half-sbs", "--vr180", "--anaglyph", "--preserve-screen-border", "--yes"):
        assert f'"{flag}"' in utils, f"iw3 CLI lacks {flag}"
    method_block = utils[utils.index('"--method"'):utils.index('"--method"') + 800]
    for m in ("row_flow_v3", "row_flow_v3_sym", "forward_fill"):
        assert f'"{m}"' in method_block
    models = "".join((r / "iw3/depth_models" / f).read_text() for f in os.listdir(r / "iw3/depth_models") if f.endswith(".py"))
    for name in ("Any_V2_S", "VDA_S", "ZoeD_N"):
        assert f'"{name}"' in models
    has_params(r / "iw3/stereo_model_factory.py", "create_stereo_model", ["method", "divergence", "device_id"])
    has_params(r / "iw3/depth_model_factory.py", "create_depth_model", ["model_type"])
    assert "NUNIF_HOME" in (r / "nunif/utils/home_dir.py").read_text()


# ---------------------------------------------------------------------------- 4DGaussians
def test_4dgaussians_contract():
    r = repo("4DGaussians")
    check_commit(r, pinned("fourdgs", "4DGaussians"))
    train = (r / "train.py").read_text()
    for flag in ("--port", "--expname", "--configs", "--save_iterations", "--test_iterations"):
        assert re.search(rf"""['"]{flag}['"]""", train), f"train.py lacks {flag}"
    assert 'desc="Training progress"' in train
    args = (r / "arguments/__init__.py").read_text()
    assert "model_path" in args and "source_path" in args
    import importlib.util
    spec = importlib.util.spec_from_file_location("fdt", ROOT / "adapters/fourdgs_train.py")
    # parse the repo's own configs with the adapter's loader
    import sys
    sys.path.insert(0, str(ROOT / "adapters"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for mode in ("multipleview", "hypernerf"):
        cfg = mod.load_config(r / "arguments" / mode / "default.py")
        assert "OptimizationParams" in cfg and "ModelHiddenParams" in cfg
    readers = (r / "scene/dataset_readers.py").read_text()
    assert "sparse_/images.bin" in readers and "points3D_multipleview.ply" in readers
    assert "poses_bounds_multipleview.npy" in (r / "scene/multipleview_dataset.py").read_text()
    has_params(r / "utils/render_utils.py", "get_state_at_time", ["pc", "viewpoint_camera"])


# ---------------------------------------------------------------------------- LichtFeld
def test_lichtfeld_cli():
    r = repo("LichtFeld-Studio")
    src = (r / "src/core/argument_parser.cpp").read_text()
    for flag in ('"--headless"', '"data-path"', '"output-path"', '"export"', '"iter"', '"strategy"', '"max-cap"', '"sh-degree"'):
        assert flag in src, f"LichtFeld CLI lacks {flag}"
    assert re.search(r'VALID_STRATEGIES = \{[^}]*"mcmc"[^}]*"mrnf"[^}]*"igs\+"', src)
    prog = (r / "src/training/progress.cpp").read_text()
    assert '" | Loss: "' in prog and '" | Splats: "' in prog
    from importlib import util
    import sys
    sys.path.insert(0, str(ROOT / "adapters"))
    spec = util.spec_from_file_location("lft", ROOT / "adapters/lichtfeld_train.py")
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.PROGRESS.search("Training [████░░] 45% 1350/3000 | Loss: 0.0312 | Splats: 123456 (+)")
    assert m and m.group(1) == "1350" and m.group(4) == "123456"


# ---------------------------------------------------------------------------- cadrille
def test_cadrille_api():
    r = repo("cadrille")
    check_commit(r, pinned("cadrille", "cadrille"))
    has_params(r / "cadrille.py", "collate", ["batch", "processor", "n_points", "eval"])
    forward = params(find_def(r / "cadrille.py", "forward", cls="Cadrille"))
    for k in ("point_clouds", "is_pc", "is_img", "pixel_values_videos", "video_grid_thw"):
        assert k in forward
    docker = (r / "Dockerfile").read_text()
    for pin in ("transformers==4.50.3", "accelerate==0.34.2", "qwen-vl-utils==0.0.10"):
        assert pin in docker and pin in json.dumps(MANIFESTS["cadrille"].model_dump())


# ---------------------------------------------------------------------------- gsplat 1.5.3
def test_gsplat_api():
    r = UP / "gsplat-1.5.3"
    if not r.exists():
        pytest.skip("gsplat v1.5.3 checkout not available")
    has_params(r / "gsplat/rendering.py", "rasterization",
               ["means", "quats", "scales", "opacities", "colors", "viewmats", "Ks", "width", "height", "near_plane",
                "far_plane", "sh_degree", "packed", "absgrad", "rasterize_mode", "render_mode"])
    has_params(r / "gsplat/strategy/mcmc.py", "step_post_backward", ["params", "optimizers", "state", "step", "info", "lr"],
               cls="MCMCStrategy")
    has_params(r / "gsplat/strategy/default.py", "step_post_backward", ["params", "optimizers", "state", "step", "info", "packed"],
               cls="DefaultStrategy")
    mcmc = (r / "gsplat/strategy/mcmc.py").read_text()
    for field in ("cap_max", "refine_start_iter", "refine_stop_iter", "refine_every"):
        assert f"{field}:" in mcmc
    assert '__version__ = "1.5.3"' in (r / "gsplat/version.py").read_text()


def test_4dgaussians_reads_our_colmap_text(tmp_path):
    """The prepare step writes COLMAP text files that 4DGaussians' own loader must read (1.1.2 bug:
    NumPy 2 reprs in points3D.txt made its float() parsing fail)."""
    np = pytest.importorskip("numpy")
    import importlib.util
    import sys
    loader = repo("4DGaussians") / "scene" / "colmap_loader.py"
    spec = importlib.util.spec_from_file_location("fourdgs_colmap_loader", loader)
    fourdgs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fourdgs)
    spec2 = importlib.util.spec_from_file_location("_colmap", ROOT / "adapters" / "_colmap.py")
    ours = importlib.util.module_from_spec(spec2)
    sys.modules["_colmap"] = ours
    spec2.loader.exec_module(ours)
    cams = {1: ours.Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))}
    imgs = {i: ours.Image(i, np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.1 * i, 0.0, 0.0]), 1, f"f{i:05d}.jpg",
                          np.array([[10.0, 12.0]]), np.array([7], dtype=np.int64)) for i in (1, 2)}
    pts = ours.Points(np.array([7], dtype=np.int64), np.array([[4.303106155129519, -1.5, 2.25]]),
                      np.array([[10, 20, 30]], dtype=np.uint8), np.array([0.5]), [(np.array([1, 2]), np.array([0, 0]))])
    ours.write_model_text(tmp_path, cams, imgs, pts)
    xyz, rgb, _ = fourdgs.read_points3D_text(str(tmp_path / "points3D.txt"))
    assert xyz.tolist() == [[4.303106155129519, -1.5, 2.25]] and rgb.tolist() == [[10, 20, 30]]
    assert set(fourdgs.read_intrinsics_text(str(tmp_path / "cameras.txt"))) == {1}
    assert sorted(e.name for e in fourdgs.read_extrinsics_text(str(tmp_path / "images.txt")).values()) == \
        ["f00001.jpg", "f00002.jpg"]
