"""The picture, video and 3D adapters with real libraries (diffusers, transformers, OpenCV) and tiny random models, on the CPU.

    OPENLIFT_TEST_STUDIO_PY   a Python with the packages of the ‘diffusion’ engine
    OPENLIFT_TEST_SHAPES_PY   a Python with the packages of the ‘triposg’ engine plus timm and kornia
    OPENLIFT_TEST_TINY        folder for the tiny models (made here with tests/diffusion/make_tiny_*.py when they are missing)
    OPENLIFT_TEST_QWEN_VOCAB  llama.cpp's models/ggml-vocab-qwen2.gguf
    OPENLIFT_UPSTREAM         pinned upstream sources (scripts/fetch_upstream.sh)

What random weights paint is noise; what is checked is everything around it: that the real pipelines accept what the adapters
pass, sizes, counts, records, which pixels may change, what is kept and what is made again.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import ADAPTERS, ROOT
from llm_helpers import messages_of, metrics_of, outputs_of

PY, SHAPES = os.environ.get("OPENLIFT_TEST_STUDIO_PY"), os.environ.get("OPENLIFT_TEST_SHAPES_PY")
SRC = Path(os.environ.get("OPENLIFT_UPSTREAM", ROOT / ".upstream")).resolve()
MAKE = Path(__file__).parent / "diffusion"
pytestmark = pytest.mark.skipif(not PY, reason="set OPENLIFT_TEST_STUDIO_PY to a Python with the diffusion engine's packages")

IDS = {"flux2-klein-4b": "flux2-klein-4b", "z-image-turbo": "z-image-turbo", "qwen-image-base": "qwen-image-base",
       "qwen-image-2512": "qwen-image-2512-gguf", "qwen-image-edit-2511": "qwen-image-edit-2511-gguf", "qwen-image-edit-base": "qwen-image-edit-base",
       "qwen-image-lightning": "qwen-image-lightning", "qwen-image-edit-lightning": "qwen-image-edit-lightning", "qwen-360": "qwen-360",
       "safety-check": "safety", "fastwan22-5b": "wan22-ti2v-5b", "wan22-5b": "wan22-ti2v-5b", "hunyuan15-i2v": "hunyuan15-i2v",
       "grounding-dino": "dino", "sam2": "sam2", "moge2": "moge2", "omnisvg-base": "omnisvg-base", "omnisvg-8b": "omnisvg-8b"}


def need(name: str) -> Path:
    if not (SRC / name).exists():
        pytest.skip(f"{SRC / name} is missing (scripts/fetch_upstream.sh)")
    return SRC / name


@pytest.fixture(scope="session")
def tiny(tmp_path_factory) -> Path:
    given = os.environ.get("OPENLIFT_TEST_TINY")
    out = Path(given) if given else tmp_path_factory.mktemp("tiny")
    out.mkdir(parents=True, exist_ok=True)
    vocab = os.environ.get("OPENLIFT_TEST_QWEN_VOCAB", "")

    def make(done: str, script: str, *args, py=PY):
        if not (out / done).exists():
            r = subprocess.run([py, "-W", "ignore", str(MAKE / script), str(out), *map(str, args)], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-3000:]
    if not (out / "wan22-ti2v-5b").exists() and not vocab:
        pytest.skip("set OPENLIFT_TEST_QWEN_VOCAB to build the tiny models")
    make("wan22-ti2v-5b", "make_tiny_models.py", vocab)
    make("sam2video", "make_tiny_pickers.py")
    if (SRC / "MoGe").exists():
        make("moge2", "make_tiny_depth.py", SRC / "MoGe", SRC / "utils3d-moge")
    if (SRC / "OmniSVG").exists():
        make("omnisvg-8b", "make_tiny_vector.py", vocab, SRC / "OmniSVG")
    lama = out / "lama" / "big-lama.pt"
    if not lama.exists():                          # a stand-in that paints the marked part grey
        lama.parent.mkdir(exist_ok=True)
        subprocess.run([PY, "-c", "import torch, sys\nf = lambda image, mask: image * (1 - mask) + 0.5 * mask\n"
                        "torch.jit.trace(f, (torch.rand(1, 3, 64, 64), torch.rand(1, 1, 64, 64))).save(sys.argv[1])", str(lama)], check=True)
    return out


@pytest.fixture
def run(tiny, tmp_path):
    def go(adapter, params, inputs=None, outputs=None, *, job="job", ok=True, env=None, py=PY, only=None, extra=None, shim=None):
        d = tmp_path / job
        step = d / "steps" / adapter
        step.mkdir(parents=True, exist_ok=True)
        models = {k: str(tiny / v) for k, v in IDS.items() if (tiny / v).exists() and (only is None or k in only)}
        models["big-lama"] = str(tiny / "lama")
        models.update(extra or {})
        (step / "spec.json").write_text(json.dumps({"job_dir": str(d), "step_dir": str(step), "inputs": inputs or {}, "params": params,
                                                    "outputs": outputs or {}, "models": models, "pythons": {}}))
        wrap = shim or ("on_cpu.py" if py == SHAPES else None)
        cmd = [py, "-W", "ignore", "-u", *([str(MAKE / wrap)] if wrap else []), str(ADAPTERS / f"{adapter}.py"), str(step / "spec.json")]
        r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "OPENLIFT_SRC": str(SRC), "OPENLIFT_TEST_AREA": "4096", **(env or {})})
        ev = [json.loads(x[5:]) for x in r.stdout.splitlines() if x.startswith("@@OL ")]
        if ok is None:
            pass
        elif ok:
            assert r.returncode == 0, f"{messages_of(ev, 'error')}\n{r.stdout[-600:]}\n{r.stderr[-2500:]}"
        else:
            assert r.returncode == 2, f"exit {r.returncode}: {r.stderr[-1500:]}"
        return d, ev
    return go


def record(path) -> dict:
    with Image.open(path) as im:
        return json.loads(im.info["OpenLift"])


@pytest.fixture
def photo(tmp_path) -> Path:
    y, x = np.mgrid[0:300, 0:400]
    a = np.stack([x / 400 * 255, y / 300 * 255, (x + y) % 64 * 4], -1).astype(np.uint8)
    f = tmp_path / "yard.png"
    Image.fromarray(a).save(f)
    return f


# ----------------------------------------------------------------------------- pictures
@pytest.mark.parametrize("model,name", [("klein", "FLUX.2 klein"), ("zimage", "Z-Image"), ("qwen", "Qwen-Image")])
def test_words_to_pictures(run, model, name):
    d, ev = run("image_generate", {"prompt": "a brass astrolabe", "model": model, "variants": 2, "ratio": "3:2", "megapixels": 0.02, "seed": 7, "style": "flat"})
    paths = outputs_of(ev)["image_paths"]
    a, b = (record(p) for p in paths)
    w, h = Image.open(paths[0]).size
    assert len(paths) == 2 and abs(w / h - 1.5) < 0.15 and w % 16 == h % 16 == 0
    assert (a["seed"], b["seed"]) == (7, 8) and a["generated"] and name in a["model"] and a["prompt"].startswith("a brass astrolabe. Flat vector")
    assert b"trainedAlgorithmicMedia" in Path(paths[0]).read_bytes(), "marked as made by AI, in the standard way (IPTC)"
    assert name in metrics_of(ev)["model"]


def test_a_first_frame_made_from_pictures_of_things(run, photo):
    d, ev = run("image_edit", {"prompt": "the bucket rolls across a yard", "as_first_frame": True, "input_key": "references",
                               "variants": 1, "ratio": "16:9", "model": "auto", "megapixels": 0.02, "seed": 3},
                {"references": [str(photo)]})
    f = outputs_of(ev)["image_path"]
    w, h = Image.open(f).size
    assert abs(w / h - 16 / 9) < 0.15
    r = record(f)
    assert r["prompt"].startswith("One still frame from a film: the bucket rolls across a yard.") and r["from"] == [photo.name]


def test_automatic_takes_what_is_there(run):
    _, ev = run("image_generate", {"prompt": "a lamp", "megapixels": 0.02, "variants": 1}, only=["safety-check", "flux2-klein-4b"])
    assert "klein" in metrics_of(ev)["model"]
    _, ev = run("image_generate", {"prompt": "a lamp", "megapixels": 0.02, "variants": 1}, only=["safety-check"], ok=False)
    assert "Engines" in messages_of(ev, "error")[0]


def test_all_around_and_one_object(run):
    d, ev = run("image_generate", {"prompt": "a cave with paintings", "ratio": "360", "megapixels": 0.03, "variants": 1})
    w, h = Image.open(outputs_of(ev)["image_path"]).size
    assert w == 2 * h and "360 degree" in record(outputs_of(ev)["image_path"])["prompt"]
    d, ev = run("image_generate", {"prompt": "a palace guard", "for_3d": "figure", "look": "wood", "megapixels": 0.02, "variants": 1, "out_dir": "picture"}, job="b")
    f = Path(outputs_of(ev)["image_path"])
    assert f.parent.name == "picture" and all(x in record(f)["prompt"] for x in ("Carved from wood", "A-pose", "from head to feet"))


def test_a_picture_is_not_made_of_everything(run, tiny):
    _, ev = run("image_generate", {"prompt": "an erotic scene", "megapixels": 0.02}, ok=False)
    assert "does not make sexual" in messages_of(ev, "error")[0]
    _, ev = run("image_generate", {"prompt": "a lamp", "megapixels": 0.02}, only=["flux2-klein-4b"], ok=False)
    assert "safety check" in messages_of(ev, "error")[0], "without the check nothing is painted"


def test_changing_a_picture_by_instruction(run, photo):
    d, ev = run("image_edit", {"prompt": "make it night", "model": "klein", "variants": 1, "megapixels": 0.02}, {"image": [str(photo)]})
    p = outputs_of(ev)["image_path"]
    w, h = Image.open(p).size
    assert abs(w / h - 4 / 3) < 0.12 and [e["before"] for e in ev if e["type"] == "artifact"] == [str(photo)]


@pytest.mark.skipif(not os.environ.get("OPENLIFT_TEST_FACE"), reason="set OPENLIFT_TEST_FACE to a photo of a person")
def test_people_in_photos_are_not_redrawn_or_animated(run):
    face = os.environ["OPENLIFT_TEST_FACE"]
    for adapter, params, inputs in (("image_edit", {"prompt": "make it night"}, {"image": [face]}), ("video_generate", {"prompt": "smile"}, {"image": face}),
                                    ("omnisvg_draw", {}, {"image": [face]})):
        _, ev = run(adapter, params, inputs, ok=False, job=adapter)
        assert "shows a face" in messages_of(ev, "error")[0], adapter


def test_only_the_painted_part_changes(run, photo, tmp_path):
    part = np.zeros((150, 200), np.uint8)                                     # half the picture's size, as the painter saves it
    part[60:90, 80:120] = 255
    Image.fromarray(part).save(tmp_path / "part.png")
    before = np.asarray(Image.open(photo))
    near = np.zeros(before.shape[:2], bool)
    near[100:200, 140:260] = True                                             # the part, doubled, with its soft edge
    for action in ("remove", "add", "change"):
        d, ev = run("image_fill", {"action": action, "prompt": "a clay lamp", "variants": 1, "seed": 3}, {"image": str(photo), "mask": str(tmp_path / "part.png")}, job=action)
        after = np.asarray(Image.open(outputs_of(ev)["image_path"]).convert("RGB"))
        assert after.shape == before.shape and (after[~near] == before[~near]).all(), f"{action}: a pixel outside changed"
        assert np.abs(after[135:165, 180:220].astype(int) - before[135:165, 180:220]).mean() > 8, action
    d, ev = run("image_fill", {"action": "extend", "extend_to": "16:9", "keep_at": "left", "variants": 1}, {"image": str(photo)}, job="extend")
    after = np.asarray(Image.open(outputs_of(ev)["image_path"]).convert("RGB"))
    assert after.shape[0] == 300 and abs(after.shape[1] / 300 - 16 / 9) < 0.03 and (after[:, :340] == before[:, :340]).all()


def test_finding_a_part_by_name(run, photo):
    # what random weights find is anybody's guess, so only the way there is checked: words → boxes → one outline
    d, ev = run("image_fill", {"action": "remove", "pick": "the bucket", "pick_confidence": 0.05, "pick_every": False}, {"image": str(photo)}, ok=None)
    assert metrics_of(ev)["parts"] == 1 and ("mask_path" in outputs_of(ev) or "is marked" in messages_of(ev, "error")[0]), messages_of(ev, "error")
    _, ev = run("image_fill", {"action": "remove", "pick": "the bucket", "pick_confidence": 1.01}, {"image": str(photo)}, ok=False, job="b")
    assert "was not found" in messages_of(ev, "error")[0]


def test_one_object_cut_out_of_several_pictures(run, photo, tmp_path):
    second = tmp_path / "side.png"
    from PIL import Image
    Image.open(photo).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(second)
    weights = os.environ.get("OPENLIFT_TEST_BIREFNET")      # BiRefNet-general-epoch_244.pth, 0.9 GB, from its GitHub release
    if not weights:
        pytest.skip("set OPENLIFT_TEST_BIREFNET")
    d, ev = run("object_cutout", {"pick": "the bucket", "pick_confidence": 0.05}, {"image": [str(photo), str(second)]}, ok=None,
                extra={"birefnet-general": weights})
    errors = messages_of(ev, "error")
    if errors:                                   # random weights may find nothing; then the picture is named
        assert "photo" in errors[0] or "side.png" in errors[0], errors
    else:
        out = outputs_of(ev)
        assert len(out["image_paths"]) == 2 and out["image_path"] == out["image_paths"][0]
        assert [Path(x).exists() for x in out["image_paths"]] == [True, True]


def test_enlarging_tile_by_tile_leaves_no_trace():
    code = """
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import image_upscale as U
class Net:                       # doubles the size and looks 5 pixels around, like a small network
    scale = 2
    def __call__(self, x):
        k = torch.ones(3, 1, 11, 11) / 121
        y = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (5,) * 4, mode="reflect"), k, groups=3)
        return y.repeat_interleave(2, 2).repeat_interleave(2, 3)
a = np.random.default_rng(0).integers(0, 255, (150, 210, 3), np.uint8)
whole = U.enlarge(Net(), a, "cpu", torch.float32, 4096)
tiles = U.enlarge(Net(), a, "cpu", torch.float32, 64)
assert whole.shape == (300, 420, 3) and np.abs(whole.astype(int) - tiles).max() <= 1
wrap = np.pad(a, [(0, 0), (32, 32), (0, 0)], mode="wrap")
seamless = U.enlarge(Net(), wrap, "cpu", torch.float32, 64)[:, 64:-64]
turned = U.enlarge(Net(), np.roll(wrap[:, 32:-32], 105, 1), "cpu", torch.float32, 64)
assert np.abs(np.roll(seamless, 210, 1)[:, 150:270].astype(int) - turned[:, 150:270]).max() <= 1, "a seam at the back of the 360° picture"
import object_cutout as C
soft = np.zeros((60, 60), np.float32); soft[10:50, 10:50] = 1; soft[9, 10:50] = 0.5
inner = np.zeros((60, 60), bool); inner[12:48, 12:48] = True
m, used = C.blend(soft, inner, 3)
assert used and m[9, 20] == 0.5 and m[30, 30] == 1 and m[5, 5] == 0
other = np.zeros((60, 60), bool); other[52:58, 2:20] = True
m, used = C.blend(soft, other, 3)
assert not used and (m == other).all(), "the edge finder looked at another object: the outline alone counts"
"""
    r = subprocess.run([PY, "-W", "ignore", "-c", code, str(ADAPTERS)], capture_output=True, text=True, env={**os.environ, "OPENLIFT_SRC": str(SRC)})
    assert r.returncode == 0, r.stderr[-1500:]


# ----------------------------------------------------------------------------- video and film
def test_a_clip_and_its_continuation(run, photo):
    import sys
    sys.path.insert(0, str(ADAPTERS))
    import _video
    d, ev = run("video_generate", {"prompt": "leaves move in the wind", "seconds": 6, "model": "fast", "size": "480p", "variants": 1, "seed": 1}, {"image": str(photo)})
    f = outputs_of(ev).get("video_path") or outputs_of(ev)["video_paths"][0]
    info = _video.probe(f)
    assert info["fps"] == 24 and info["seconds"] == pytest.approx(6, abs=0.3)
    side = json.loads(Path(f).with_suffix(".json").read_text())
    assert side["generated"] and side["frames"] == round(info["seconds"] * 24)


def test_a_film_paints_again_only_what_was_changed(run, tmp_path):
    film = {"title": "T", "look": "cartoon", "ratio": "16:9", "language": "en", "cast": [{"name": "Tara", "look": "A girl in yellow"}, {"name": "Old Ram", "look": "A man with a cane"}],
            "shots": [{"id": 1, "picture": "Tara waves", "movement": "She waves", "narration": "", "seconds": 2, "cast": ["Tara"], "seed_shift": 0},
                      {"id": 2, "picture": "A river", "movement": "It flows", "narration": "", "seconds": 2, "cast": [], "seed_shift": 0},
                      {"id": 3, "picture": "Ram sits", "movement": "He nods", "narration": "", "seconds": 2, "cast": ["Old Ram"], "seed_shift": 0}]}

    def painted(ev):
        return [e["label"] for e in ev if e["type"] == "artifact"]

    def go():
        (folder / "storyboard.json").write_text(json.dumps(film))
        _, ev = run("film_frames", {"megapixels": 0.02, "seed": 5})
        got = painted(ev)
        _, ev = run("film_clips", {"model": "fast", "size": "480p", "seed": 5})
        return got, [x.split(" ·")[0] for x in painted(ev)]
    folder = tmp_path / "job" / "film"
    folder.mkdir(parents=True)
    assert go() == (["Character · Tara", "Character · Old Ram", "Shot 1", "Shot 2", "Shot 3"], ["Shot 1", "Shot 2", "Shot 3"])
    assert go() == ([], []), "nothing is made twice"
    film["shots"][1]["movement"] = "It floods"
    assert go() == ([], ["Shot 2"]), "another movement: only the clip"
    film["shots"][1]["picture"] = "A dry river bed"
    assert go() == (["Shot 2"], ["Shot 2"]), "another picture: the picture and its clip"
    film["cast"][0]["look"] = "A girl in green"
    assert go() == (["Character · Tara", "Shot 1"], ["Shot 1"]), "a person looks different: every shot with her"


# ----------------------------------------------------------------------------- vectors and scenes
def test_omnisvg_draws_the_shape_its_tokens_say(run, photo):
    need("OmniSVG")
    d, ev = run("omnisvg_draw", {"prompt": "a blue leaf icon", "versions": 2, "max_tokens": 256, "width_mm": 80})
    svgs = [Path(p).read_text("utf-8") for p in outputs_of(ev)["svg_paths"]]
    assert len(svgs) == 2 and 'width="80mm" height="80mm"' in svgs[0] and '<path fill="#2266cc" d="M20 30 L180 40 C190 80 170 150 100 180' in svgs[0]
    d, ev = run("omnisvg_draw", {"versions": 1, "max_tokens": 256}, {"image": [str(photo)]}, job="b")
    text = Path(outputs_of(ev)["svg_path"]).read_text("utf-8")
    assert 'viewBox="0 0 200 150"' in text and "M20 5 L180 15" in text, "a picture that is not square keeps its shape"


def test_a_picture_becomes_a_scene_with_the_real_depth_code(run, photo):
    need("MoGe")
    d, ev = run("picture_to_scene", {"scene_detail": 256}, {"image": str(photo)})
    out = outputs_of(ev)
    assert all(Path(out[k]).exists() for k in ("splat_path", "spz_path", "mesh_path")) and metrics_of(ev)["kind"] == "flat picture"
    wide = photo.with_name("around.png")
    Image.open(photo).resize((800, 400)).save(wide)
    d, ev = run("picture_to_scene", {"scene_detail": 256, "merge_width": 128}, {"image": str(wide)}, job="b")
    assert metrics_of(ev)["kind"] == "360°" and 0.6 < metrics_of(ev)["splats"] / (256 * 128) < 1.3
    _, ev = run("picture_to_scene", {"view": "360"}, {"image": str(photo)}, job="c", ok=False)
    assert "twice as wide" in messages_of(ev, "error")[0]


# ----------------------------------------------------------------------------- shapes
@pytest.fixture(scope="session")
def shapes(tiny):
    if not SHAPES:
        pytest.skip("set OPENLIFT_TEST_SHAPES_PY to a Python with the triposg engine's packages")
    need("PartCrafter")
    need("Hunyuan3D-2.1")
    if not (tiny / "hunyuan3d").exists():
        subprocess.run([SHAPES, "-W", "ignore", str(MAKE / "make_tiny_shapes.py"), str(tiny), str(SRC / "PartCrafter"), str(SRC / "Hunyuan3D-2.1")], check=True)
    return {"partcrafter": str(tiny / "partcrafter"), "hunyuan3d-shape": str(tiny / "hunyuan3d")}


@pytest.fixture
def cut(tmp_path) -> str:
    im = Image.new("RGBA", (300, 240), (0, 0, 0, 0))
    im.paste((180, 90, 40, 255), (80, 50, 220, 200))
    im.save(tmp_path / "chair.png")
    return str(tmp_path / "chair.png")


def test_one_picture_to_parts(run, shapes, cut):
    d, ev = run("partcrafter_mesh", {"parts": 3, "steps": 2, "detail": 4, "tokens": 64, "faces": 3000, "allow_cpu": True}, {"image": cut}, py=SHAPES, extra=shapes)
    out = outputs_of(ev)
    assert metrics_of(ev)["parts"] == 3 and metrics_of(ev)["triangles"] <= 3100 and len(list(Path(out["parts_dir"]).glob("part-0*.stl"))) == 3
    head = Path(out["mesh_path"]).read_bytes()
    doc = json.loads(head[20:20 + int.from_bytes(head[12:16], "little")])
    assert sorted(n["name"] for n in doc["nodes"] if "mesh" in n) == ["part_01", "part_02", "part_03"]
    assert len({tuple(m["pbrMetallicRoughness"]["baseColorFactor"]) for m in doc["materials"]}) == 3
    seen = np.asarray(Image.open(out["source_image"]).convert("RGB"))
    assert (seen[0, 0] == 255).all() and (seen[seen.shape[0] // 2, seen.shape[1] // 2] == [180, 90, 40]).all(), "centred on white"


def test_one_picture_to_a_shape(run, shapes, cut):
    d, ev = run("hunyuan3d_mesh", {"steps": 2, "octree": 32, "faces": 2000, "allow_cpu": True}, {"image": cut}, py=SHAPES, extra=shapes)
    assert metrics_of(ev)["triangles"] <= 2000 and Path(outputs_of(ev)["mesh_path"]).exists()
    # a picture made by an earlier step comes before the user's own (words → picture → shape; a named object cut out)
    other = Path(cut).with_name("made.png")
    shutil.copy(cut, other)
    d, ev = run("hunyuan3d_mesh", {"steps": 2, "octree": 32, "allow_cpu": True}, {"image": cut}, {"image_path": str(other)}, py=SHAPES, extra=shapes, job="b")
    assert Path(outputs_of(ev)["mesh_path"]).name.startswith("made")


def test_window_attention_gives_what_natten_gives():
    """tests/data/natten_reference.npz: outputs of NATTEN 0.17.5 (through NAF's own layer), which OpenLift does without."""
    code = """
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import _naf
z = np.load(sys.argv[2])
for i in (0, 1):
    q, k, v, want = (torch.from_numpy(z[f"{n}{i}"]).float() for n in "qkvr")
    got = _naf.attend(q, k, v, 4)
    assert got.shape == want.shape and (got - want).abs().max() < 2e-6 * max(1, want.abs().max()), (got - want).abs().max()
"""
    r = subprocess.run([PY, "-W", "ignore", "-c", code, str(ADAPTERS), str(Path(__file__).parent / "data" / "natten_reference.npz")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]


# ----------------------------------------------------------------------------- a subject followed through a video (2.7.2)
def ffmpeg() -> str:
    """The ffmpeg of the diffusion environment (imageio-ffmpeg's)."""
    return subprocess.run([PY, "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"], capture_output=True,
                          text=True, check=True).stdout.strip()


@pytest.fixture
def clip(tmp_path) -> Path:
    """A red ball rolling across a light wall, 20 frames at 24 per second."""
    w, h = 320, 180
    out = tmp_path / "ball.mp4"
    p = subprocess.Popen([ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                          f"{w}x{h}", "-r", "24", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    y, x = np.mgrid[0:h, 0:w]
    for i in range(20):
        f = np.full((h, w, 3), 230, np.uint8)
        f[(x - 60 - 8 * i) ** 2 + (y - 90) ** 2 < 900] = (200, 40, 40)
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return out


def test_a_named_subject_is_followed_and_cut_out(run, tiny, clip):
    """Grounding DINO finds it, SAM 2.1's video model follows it frame by frame (made sure of itself: random weights
    never see anything), and every frame is written transparent around it, with the previews."""
    d, ev = run("video_cutout", {"pick": "ball", "threshold": 0.0, "previews": True}, {"video": str(clip)},
                extra={"sam2": str(tiny / "sam2video")}, shim="sure_tracker.py")
    out = outputs_of(ev)
    names = sorted(p.name for p in Path(out["frames_dir"]).iterdir())
    assert names == [f"frame_{i:05d}.png" for i in range(1, 21)] and out["frames"] == 20 and out["fps"] == 24.0
    first = np.asarray(Image.open(out["image_path"]))
    assert first.shape == (180, 320, 4) and 0.2 < (first[..., 3] > 127).mean() < 0.3, "the middle half, as the stand-in says"
    probe = subprocess.run([ffmpeg(), "-hide_banner", "-c:v", "libvpx-vp9", "-i", str(d / "outputs" / "ball.webm")],
                           capture_output=True, text=True).stderr
    assert "yuva420p" in probe, "a WebM that keeps the transparency"
    labels = [e["label"] for e in ev if e["type"] == "artifact"]
    assert any("on green" in x for x in labels) and any("mask" in x.lower() for x in labels) and len(labels) == 5


def test_a_subject_lost_in_most_frames_stops_the_job(run, tiny, clip):
    _, ev = run("video_cutout", {"pick": "ball", "threshold": 0.0}, {"video": str(clip)}, extra={"sam2": str(tiny / "sam2video")}, ok=False)
    assert "was lost in 20 of 20 frames" in messages_of(ev, "error")[0]


def test_a_subject_that_is_not_there(run, tiny, clip):
    _, ev = run("video_cutout", {"pick": "giraffe", "threshold": 1.01, "start": 0.2}, {"video": str(clip)},  # no score is that high
                extra={"sam2": str(tiny / "sam2video")}, ok=False)
    assert "‘giraffe’ was not found in the first frame (at 0.2 s)" in messages_of(ev, "error")[0]


def test_frames_only_without_a_name(run, clip):
    _, ev = run("video_cutout", {"seconds": 0.5, "rate": "12"}, {"video": str(clip)}, only=[])
    out = outputs_of(ev)
    assert out["frames"] == 6 and out["fps"] == 12.0 and Image.open(out["image_path"]).mode == "RGB"
