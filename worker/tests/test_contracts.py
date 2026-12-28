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


# ---------------------------------------------------------------------------- ActionMeshV2 (2.7.2)
def test_actionmeshv2_api():
    """What actionmesh_animate.py calls, the stage messages and progress bar it follows, and the sources it shares:
    ActionMeshV2's submodules are the TripoSG and TripoSplat commits OpenLift already pins."""
    import sys
    r = repo("ActionMeshV2")
    check_commit(r, pinned("actionmesh", "ActionMeshV2"))
    check_commit(repo("TripoSplat-Training"), pinned("actionmesh", "TripoSplat-Training"))
    tree = subprocess.run(["git", "ls-tree", "HEAD", "third_party/"], cwd=r, capture_output=True, text=True).stdout
    subs = dict(reversed(line.split()[2:4]) for line in tree.splitlines())
    assert subs == {"third_party/TripoSG": pinned("triposg", "TripoSG"), "third_party/TripoSplat": pinned("triposplat", "TripoSplat"),
                    "third_party/TripoSplat-Training": pinned("actionmesh", "TripoSplat-Training")}
    assert pinned("actionmesh", "TripoSplat") == pinned("triposplat", "TripoSplat")
    pipe = r / "actionmeshv2/pipeline.py"
    has_params(pipe, "from_pretrained", ["weights", "representation", "dinov2", "triposg", "triposplat", "device", "verbose"],
               cls="ActionMeshV2")
    has_params(pipe, "load_models", ["generate", "couple"], cls="ActionMeshV2")
    has_params(pipe, "animate", ["frames", "asset"], cls="ActionMeshV2")
    text = pipe.read_text()
    assert 'logging.getLogger("actionmeshv2")' in text and re.search(r"^from tqdm import tqdm", text, re.M)
    assert 'desc="Motion diffusion"' in text and "progress.update(done - progress.n)" in text
    assert "window_size: int = 16" in text and "seed: int = 42" in text and "low_vram: bool = False" in text
    sys.path.insert(0, str(ROOT / "adapters"))
    try:
        import actionmesh_animate as am
    except ImportError:
        pytest.skip("numpy")
    assert am.WINDOW == 16
    for start, _, _ in am.STAGES:
        assert f'_stage("{start}' in text or f'_stage(f"{start}' in text, f"no stage ‘{start}…’ in pipeline.py"
    assert re.search(r"^from tqdm import tqdm", (r / "actionmeshv2/models/flow.py").read_text(), re.M)
    video = r / "actionmeshv2/video.py"
    has_params(video, "load_frames", ["path", "start_frame", "stride", "max_frames"])
    has_params(video, "preprocess_frames", ["frames", "background_remover", "padding"])
    has_params(video, "__init__", ["device", "weights", "local_dir"], cls="BackgroundRemover")
    has_params(video, "has_valid_alpha", ["frame", "min_ratio"])
    find_def(video, "on_white")
    mesh = r / "actionmeshv2/representations/mesh/representation.py"
    has_params(mesh, "save", ["output_dir", "fps", "save_frames", "glb_format"], cls="MeshAnimation")
    has_params(mesh, "check_mesh_file", ["path"])
    mtext = mesh.read_text()
    assert 'GLB_FORMATS = ("skinned", "morph")' in mtext and 'ASSET_EXTENSIONS = (".glb", ".obj")' in mtext
    assert "face_decimation: int = 100_000" in mtext and "source_glb: bytes | None = None" in mtext
    assert "unsupported required extensions" in (r / "actionmeshv2/representations/mesh/export.py").read_text()
    splats = r / "actionmeshv2/representations/gaussians/representation.py"
    has_params(splats, "save", ["output_dir"], cls="GaussiansAnimation")
    stext = splats.read_text()
    assert 'os.path.join(output_dir, "gaussians", f"frame_{t:03d}.ply")' in stext
    assert 'importlib.util.find_spec("deg")' in stext and "import triposplat" in stext
    assert '"f_dc_0", "f_dc_1", "f_dc_2"' in (r / "actionmeshv2/representations/gaussians/gaussians.py").read_text()
    assert "with Y as up axis" in (r / "README.md").read_text(), "ActionMeshV2's assets are Y-up: OpenLift's splats are turned"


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


# ---------------------------------------------------------------------------- 2.7: pictures, video, motion and more 3D
def flags_of(path: Path) -> set[str]:
    return set(re.findall(r"""["'](--[A-Za-z][A-Za-z0-9_-]*)["']""", path.read_text()))


def passed_by(adapter: str) -> set[str]:
    return flags_of(ROOT / "adapters" / adapter)


def test_pixal3d_api():
    r = repo("Pixal3D")
    check_commit(r, pinned("pixal3d", "Pixal3D"))
    pipe = r / "pixal3d/pipelines/pixal3d_image_to_3d.py"
    has_params(pipe, "run", ["image", "camera_params", "seed", "sparse_structure_sampler_params", "shape_slat_sampler_params",
                             "tex_slat_sampler_params", "preprocess_image", "return_latent", "pipeline_type", "max_num_tokens"], cls="Pixal3DImageTo3DPipeline")
    text = pipe.read_text()
    for name in ("image_cond_model_ss", "image_cond_model_shape_512", "image_cond_model_shape_1024", "image_cond_model_tex_1024", "low_vram", "pbr_attr_layout"):
        assert name in text, name
    found = next(f for f in r.rglob("*.py") if "class DinoV3ProjFeatureExtractor" in f.read_text())
    has_params(found, "__init__", ["model_name", "image_size", "grid_resolution", "use_naf_upsample", "naf_target_size"], cls="DinoV3ProjFeatureExtractor")


def test_pixal3d_multi_view_api():
    """What pixal3d_mesh.py hands the multi-view pipeline is what inference_mv.load_views builds, and our orbit cameras
    are the ones of Pixal3D's own example."""
    import json
    import sys
    r = repo("Pixal3D")
    mv = r / "pixal3d/pipelines/pixal3d_mv_image_to_3d.py"
    find_def(mv, "run_mv", cls="Pixal3DMVImageTo3DPipeline")
    text = mv.read_text()
    for key in ("'images'", "'camera_angle_x'", "'camera_distance'", "'transform_matrix'", "'mesh_scale'"):
        assert key in text, key
    found = next(f for f in r.rglob("*.py") if "class DinoV3ProjMultiViewFeatureExtractor" in f.read_text())
    has_params(found, "__init__", ["multiview_fusion"], cls="DinoV3ProjMultiViewFeatureExtractor")
    loader = (r / "inference_mv.py").read_text()
    assert 'CONFIG_FILE = "pipeline_mv.json"' in loader and "rgb * alpha.unsqueeze(0)" in loader and "LANCZOS" in loader
    sys.path.insert(0, str(ROOT / "adapters"))
    try:
        import numpy as np
        import pixal3d_mesh
    except ImportError:
        pytest.skip("numpy")
    ex = json.loads((r / "assets/mv_images/example/transforms.json").read_text())
    for frame, azimuth in zip(ex["frames"], pixal3d_mesh.ORBITS["right"]):
        d = float(np.linalg.norm(np.array(frame["transform_matrix"])[:3, 3]))
        assert np.allclose(pixal3d_mesh.camera_to_world(azimuth, d), frame["transform_matrix"], atol=1e-9), frame["file_path"]


def test_naf_layers_we_stand_in_for():
    r = repo("NAF")
    check_commit(r, pinned("pixal3d", "NAF"))
    layers = r / "src/layers/attentions.py"
    has_params(layers, "forward", ["q", "k", "v"], cls="CrossAttention")
    text = layers.read_text()
    assert "na2d(" in text and "self.num_heads" in text and "self.kernel_size" in text, "what _naf.attend takes the place of"
    find_def(r / "src/model/naf.py", "forward", cls="NAF")


def test_moge_api():
    r = repo("MoGe")
    check_commit(r, pinned("diffusion", "MoGe"))
    assert pinned("pixal3d", "MoGe") == pinned("diffusion", "MoGe"), "both engines read the same weights"
    has_params(r / "moge/model/v2.py", "infer", ["image", "fov_x", "apply_mask", "use_fp16"], cls="MoGeModel")
    pano = r / "moge/utils/panorama.py"
    has_params(pano, "split_panorama_image", ["image", "extrinsics", "intrinsics", "resolution"])
    has_params(pano, "merge_panorama_depth", ["width", "height", "distance_maps", "pred_masks", "extrinsics", "intrinsics"])
    find_def(pano, "get_panorama_cameras")
    u = repo("utils3d-moge")
    check_commit(u, pinned("diffusion", "utils3d-moge"))
    assert (u / "utils3d_moge").is_dir()


def test_birefnet_api():
    r = repo("BiRefNet")
    for engine in ("diffusion", "hunyuan3d", "partcrafter"):
        check_commit(r, pinned(engine, "BiRefNet"))
    has_params(r / "models/birefnet.py", "__init__", ["bb_pretrained"], cls="BiRefNet")
    shas = {next(m.sha256 for m in MANIFESTS[e].models if m.id == "birefnet-general") for e in ("diffusion", "hunyuan3d", "partcrafter")}
    assert len(shas) == 1, "one download serves all three"


def test_seedvr2_options():
    r = repo("SeedVR2")
    check_commit(r, pinned("diffusion", "SeedVR2"))
    asked = passed_by("video_upscale.py")
    assert len(asked) > 10 and asked <= flags_of(r / "inference_cli.py"), asked - flags_of(r / "inference_cli.py")


def test_kimodo_options():
    r = repo("kimodo")
    check_commit(r, pinned("kimodo", "kimodo"))
    known = flags_of(r / "kimodo/scripts/generate.py")
    asked = passed_by("motion_text.py")
    assert {"--bvh", "--duration", "--no-postprocess"} <= asked <= known, asked - known
    code = "\n".join(f.read_text() for f in (r / "kimodo").rglob("*.py"))
    for name in ("CHECKPOINT_DIR", "TEXT_ENCODER_MODE", "TEXT_ENCODERS_DIR", "TEXT_ENCODER_DEVICE"):
        assert name in code, f"Kimodo no longer reads {name}"


def test_hunyuan3d_api():
    r = repo("Hunyuan3D-2.1")
    check_commit(r, pinned("hunyuan3d", "Hunyuan3D-2.1"))
    f = r / "hy3dshape/hy3dshape/pipelines.py"
    has_params(f, "from_pretrained", ["model_path", "device", "dtype"], cls="Hunyuan3DDiTPipeline")
    has_params(f, "__call__", ["image", "num_inference_steps", "guidance_scale", "generator", "octree_resolution", "num_chunks", "output_type"],
               cls="Hunyuan3DDiTFlowMatchingPipeline")
    text = f.read_text()
    text = text[text.index("class Hunyuan3DDiTFlowMatchingPipeline"):]
    assert 'kwargs.pop("callback"' in text and "callback(step_idx, t, outputs)" in text, "how the progress bar moves"
    assert "UNITED KINGDOM AND SOUTH KOREA" in (r / "LICENSE").read_text().upper(), "the licence's territory is what the engine card says"


def test_partcrafter_api():
    r = repo("PartCrafter")
    check_commit(r, pinned("partcrafter", "PartCrafter"))
    has_params(r / "src/pipelines/pipeline_partcrafter.py", "__call__",
               ["image", "num_inference_steps", "num_tokens", "guidance_scale", "generator", "attention_kwargs", "dense_octree_depth",
                "hierarchical_octree_depth", "max_num_expanded_coords"], cls="PartCrafterPipeline")
    users = [f.relative_to(r).as_posix() for f in r.rglob("*.py") if re.search(r"^\s*(from|import) torch_cluster", f.read_text(), re.M)]
    assert users == ["src/models/autoencoders/autoencoder_kl_triposg.py"], "the stand-in for torch_cluster covers one unused function"


def test_omnisvg_tables():
    r = repo("OmniSVG")
    check_commit(r, pinned("diffusion", "OmniSVG"))
    for name in ("process_generated_tokens", "raster_svg", "token_to_color"):
        find_def(r / "tokenizer.py", name, cls="SVGTokenizer")
    text = (r / "config.yaml").read_text()
    assert "OmniSVG/OmniSVG1.1_8B" in text and "Qwen/Qwen2.5-VL-7B-Instruct" in text
    m = MANIFESTS["diffusion"]
    assert m.model("omnisvg-8b").repo == "OmniSVG/OmniSVG1.1_8B" and m.model("omnisvg-base").repo == "Qwen/Qwen2.5-VL-7B-Instruct"
