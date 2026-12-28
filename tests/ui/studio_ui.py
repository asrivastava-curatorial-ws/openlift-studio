"""The parts of the interface that came with 2.7, in a real browser: Image Studio with the part painter, ✨ Improve now and
its undo, the results gallery, before/after, body motions, animated models, standing inside a scene, storyboards.

    python3 tests/ui/studio_ui.py prepare /tmp/ol-studio          (a Python with numpy, scipy, Pillow and OpenCV)
    start a worker: python -m openlift_worker --data-dir /tmp/ol-studio --adapters-dir /tmp/ol-studio/adapters serve \\
                    --port 8771 --token testtoken --ui-dir ui/dist
    OPENLIFT_UI_URL=http://127.0.0.1:8771 python3 tests/ui/studio_ui.py run /tmp/ol-studio
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = os.environ.get("OPENLIFT_UI_URL", "http://127.0.0.1:8771")
TOKEN = os.environ.get("OPENLIFT_UI_TOKEN", "testtoken")
CHROME = os.environ.get("OPENLIFT_CHROME", "/usr/bin/google-chrome")
SHOTS = Path(os.environ.get("OPENLIFT_UI_SHOTS", "/tmp/ui-studio"))

STUBS = {
    "enhance_prompt": """
        import time, _ol
        spec = _ol.load_spec(); p = spec.params
        _ol.progress(0.5, "Writing the prompt"); time.sleep(0.6)
        _ol.output("enhanced", {"kind": p["enhance_kind"], "fields": {"prompt": f"[{p['enhance_kind']}] a detailed version of: {p['prompt']}"},
                                "notes": ["Assumed: evening light"], "model": "stub"})
    """,
    "image_fill": """
        import shutil, _ol
        spec = _ol.load_spec()
        out = spec.out_dir("pictures") / "yard-removed.png"
        shutil.copy(spec.input_list("mask")[0], spec.out_dir("pictures") / "mask.png")
        shutil.copy(spec.input_list("image")[0], out)
        _ol.artifact("image", out, "Removed", before=str(spec.input_list("image")[0]))
        _ol.output("image_path", str(out))
    """,
}


def animated_glb(path: Path) -> None:
    """A box with two clips (turn, slide), written by hand."""
    import numpy as np
    v = np.array([[x, y, z] for x in (-.5, .5) for y in (0, 1) for z in (-.5, .5)], "<f4")
    f = np.array([0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3], "<u2")
    t = np.linspace(0, 2, 9).astype("<f4")
    a = np.linspace(0, np.pi, 9)
    q = np.stack([0 * a, np.sin(a), 0 * a, np.cos(a)], 1).astype("<f4")
    m = np.stack([np.sin(a * 2), 0 * a, 0 * a], 1).astype("<f4")
    blobs, views, off = [], [], 0
    for arr in (v, f, t, q, m):
        b = arr.tobytes() + b"\0" * (-arr.nbytes % 4)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes})
        blobs.append(b)
        off += len(b)

    def acc(i, n, kind, comp, **k):
        return {"bufferView": i, "componentType": comp, "count": n, "type": kind, **k}
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "box"}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}], "buffers": [{"byteLength": off}], "bufferViews": views,
           "accessors": [acc(0, 8, "VEC3", 5126, min=v.min(0).tolist(), max=v.max(0).tolist()), acc(1, 36, "SCALAR", 5123),
                         acc(2, 9, "SCALAR", 5126, min=[0.0], max=[2.0]), acc(3, 9, "VEC4", 5126), acc(4, 9, "VEC3", 5126)],
           "animations": [{"name": name, "channels": [{"sampler": 0, "target": {"node": 0, "path": where}}], "samplers": [{"input": 2, "output": o}]}
                          for name, where, o in (("turn", "rotation", 3), ("slide", "translation", 4))]}
    j = json.dumps(doc).encode()
    j += b" " * (-len(j) % 4)
    data = b"".join(blobs)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(data)) + struct.pack("<I4s", len(j), b"JSON") + j
                     + struct.pack("<I4s", len(data), b"BIN\0") + data)


def actionmesh_glbs(out: Path) -> None:
    """A sphere animated as ActionMeshV2 writes it, with its own export code: a skin of 1,024 joints, and one morph
    target per frame; 48 frames at 24 per second."""
    import numpy as np
    import torch
    import trimesh
    sys.path.insert(0, str(Path(os.environ.get("OPENLIFT_UPSTREAM", ROOT / ".upstream")) / "ActionMeshV2"))
    from actionmeshv2.representations.mesh.deformation import Skinning
    from actionmeshv2.representations.mesh.export import morph_glb, skin_glb
    ball = trimesh.creation.icosphere(4)
    src = ball.export(file_type="glb")
    t, m = 48, 1024
    r = np.random.default_rng(0)
    rest = ball.vertices[r.choice(len(ball.vertices), m, replace=False)]
    near = np.argsort(((ball.vertices[:, None] - rest[None]) ** 2).sum(-1), 1)[:, :4]
    wave = np.sin(np.linspace(0, 2 * np.pi, t))[:, None, None]
    pos = rest[None] + 0.25 * wave * rest[None] * np.array([1.0, 0.0, 0.0])
    skin = Skinning(indices=torch.as_tensor(near), weights=torch.full(near.shape, 0.25), rest_positions=torch.as_tensor(rest).float(),
                    positions=torch.as_tensor(pos).float(), rotations=torch.eye(3).expand(t, m, 3, 3).clone())
    (out / "animated.glb").write_bytes(skin_glb(src, skin, 24.0))
    verts = ball.vertices[None] * (1 + 0.25 * wave * np.array([0.0, 1.0, 0.0]))
    (out / "animated-morph.glb").write_bytes(morph_glb(src, verts.astype(np.float32), 24.0))


def prepare(data: Path) -> None:
    import numpy as np
    from PIL import Image, ImageDraw
    sys.path[:0] = [str(ROOT / "adapters"), str(ROOT / "worker"), str(ROOT / "worker" / "tests")]
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(parents=True)
    # --- engines that look installed, with stand-ins for what needs a GPU
    ad = data / "adapters"
    ad.mkdir()
    shutil.copy(ROOT / "adapters" / "_ol.py", ad / "_ol.py")
    for name, body in STUBS.items():
        (ad / f"{name}.py").write_text(textwrap.dedent(body), "utf-8")
    # --- pictures
    pics = data / "photos"
    pics.mkdir()
    im = Image.new("RGB", (1200, 800), (150, 170, 190))
    g = ImageDraw.Draw(im)
    g.rectangle((0, 520, 1200, 800), fill=(120, 105, 85))
    g.ellipse((480, 300, 720, 640), fill=(180, 60, 40))
    im.save(pics / "yard.png")
    for k, name in enumerate(("front", "side")):     # two views of one object, for Pixal3D's multi-view input
        v = Image.new("RGB", (600, 600), (235, 235, 235))
        ImageDraw.Draw(v).rectangle((200 + 60 * k, 120, 400 - 60 * k, 500), fill=(90, 60, 30))
        v.save(pics / f"{name}.png")
    now = time.time()

    def job(jid: str, pipeline: str, title: str, artifacts: list[dict], n: int) -> Path:
        d = data / "jobs" / jid
        (d / "outputs").mkdir(parents=True, exist_ok=True)
        for a in artifacts:
            a["path"] = str(d / "outputs" / a["path"])
            a.setdefault("step", "s")
        step = {"id": "s", "title": title, "backend": None, "adapter": None, "params": {}, "weight": 1, "internal": None, "models": [],
                "status": "succeeded", "progress": 1.0, "message": "done", "started": now - 60 - n, "ended": now - 40 - n, "metrics": {}, "error": None}
        (d / "job.json").write_text(json.dumps({
            "id": jid, "kind": "pipeline", "pipeline": pipeline, "title": title, "inputs": {}, "params": {}, "steps": [step], "status": "succeeded",
            "progress": 1.0, "message": "done", "created": now - 70 - n, "started": now - 60 - n, "ended": now - 40 - n, "error": None,
            "job_dir": str(d), "outputs": {}, "artifacts": artifacts, "warnings": []}), "utf-8")
        return d / "outputs"

    out = job("20261222-100000-edit_image-aaaaaa", "edit_image", "Edit a picture by instruction · yard", [
        {"kind": "image", "path": "yard-1.png", "label": "Version 1", "before": str(pics / "yard.png")},
        {"kind": "image", "path": "yard-2.png", "label": "Version 2", "before": str(pics / "yard.png")}], 0)
    for k in (1, 2):
        Image.eval(im, lambda v, k=k: min(255, int(v * (0.5 if k == 1 else 1.3)))).save(out / f"yard-{k}.png")

    # --- a body motion, an animated model, a scene to stand in
    import _bvh
    out = job("20261222-100100-text_to_motion-bbbbbb", "text_to_motion", "Text → Body motion · wave", [
        {"kind": "motion", "path": "wave.bvh", "label": "Motion 1 · 2 s"}], 1)
    bvh_wave(out / "wave.bvh", _bvh, np)
    out = job("20261222-100200-animate_character-cccccc", "animate_character", "Motion → Character · box", [
        {"kind": "mesh", "path": "box.glb", "label": "Box with 2 motions", "up": "+Y", "animated": True}], 2)
    animated_glb(out / "box.glb")
    out = job("20261225-100250-video_to_animated_3d-cccddd", "video_to_animated_3d", "Video → animated 3D model · ball", [
        {"kind": "mesh", "path": "animated.glb", "label": "Animated model (48 frames, 24 fps, skin of 1,024 joints)", "up": "+Y",
         "animated": True},
        {"kind": "mesh", "path": "animated-morph.glb", "label": "Animated model (48 frames, 24 fps, one morph target per frame)",
         "up": "+Y", "animated": True}], 2)
    actionmesh_glbs(out)
    import _ol
    import picture_to_scene as S
    out = job("20261222-100300-picture_to_scene-dddddd", "picture_to_scene", "360° picture or words → 3D place · ring", [
        {"kind": "splat", "path": "ring_scene.ply", "label": "360° place", "up": "+Y", "inside": True}], 3)
    h, w = 256, 512
    dirs = S.sphere_directions(h, w)
    rgb = np.zeros((h, w, 3), np.uint8)
    for k, c in enumerate([(200, 60, 60), (60, 200, 60), (60, 60, 200), (200, 200, 60)]):      # behind-left, left … as seen in the picture
        rgb[:, k * w // 4:(k + 1) * w // 4] = c
    _ol.write_ply_gaussians(out / "ring_scene.ply", *S.splats(rgb, np.full((h, w), 3.0, np.float32), dirs, True))
    # --- a storyboard folder
    out = job("20261222-100400-story_film-eeeeee", "story_film", "Story → Animated film · steam", [
        {"kind": "storyboard", "path": "../film", "label": "Storyboard folder (2 shots)"}], 4)
    film = out.parent / "film"
    film.mkdir()
    (film / "storyboard.json").write_text(json.dumps({"title": "Steam", "language": "en", "shots": [{"narration": "One."}, {"narration": "Two."}]}))
    f = out.parent / "job.json"
    f.write_text(f.read_text().replace("outputs/../film", "film"))


def bvh_wave(path: Path, _bvh, np) -> None:
    """A figure that waves."""
    sk, n = _bvh.Skeleton.human(), 60
    local = np.tile(np.eye(3), (n, len(sk.names), 1, 1))
    local[:, sk.index["RightForeArm"]] = _bvh.axis_rot("Z", 60 + 30 * np.sin(np.linspace(0, 6 * np.pi, n)))
    _bvh.write(path, sk, np.tile([0.0, 92.0, 0.0], (n, 1)), local, 30.0)


def engines(data: Path) -> None:
    """Mark llm and diffusion as installed (their adapters here are stand-ins that need nothing)."""
    from conftest import make_ready_env
    from openlift_worker.envs import EnvManager
    from openlift_worker.manifest import load_manifests
    from openlift_worker.paths import AppPaths
    from openlift_worker.settings import SettingsStore
    paths = AppPaths(data).ensure()
    envs = EnvManager(paths, SettingsStore(paths))
    M = load_manifests()
    state = {}
    for bid, models in {"llm": ["gemma4-12b"], "diffusion": ["big-lama", "safety-check", "flux2-klein-4b", "grounding-dino", "sam2"]}.items():
        make_ready_env(paths, envs, M[bid])
        for m in models:
            d = paths.models / "fake" / m
            d.mkdir(parents=True, exist_ok=True)
            state[f"{bid}/{m}"] = {"status": "ready", "kind": "hf", "repo": M[bid].model(m).repo, "path": str(d), "bytes": 1, "completed_at": 0}
    from openlift_worker.models import ModelManager
    mm = ModelManager(paths, envs.store, envs, data / "adapters")
    mm._state.update(state)
    mm._save()


def run(data: Path) -> int:
    from playwright.sync_api import sync_playwright

    SHOTS.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, bool]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errs: list[str] = []
        page.on("pageerror", lambda e: errs.append(str(e)))
        page.on("dialog", lambda d: d.accept())
        page.goto(f"{URL}/#token={TOKEN}")
        page.locator(".sidebar").wait_for(timeout=30_000)

        def nav(label):
            page.locator(".sidebar .nav", has_text=label).first.click()

        def tab(label):
            page.locator(".subbar .seg-item", has_text=label).first.click()

        def open_tool(workspace, label):
            nav(workspace)
            tab(label)

        def restart():
            page.goto("about:blank")
            page.goto(f"{URL}/#token={TOKEN}")
            page.locator(".sidebar").wait_for(timeout=30_000)

        nav("Image Studio")
        tabs = page.locator(".subbar .seg-item").all_inner_texts()
        check("Image Studio has its five tools", len(tabs) == 5, str(tabs))
        nav("Animation")
        tabs = page.locator(".subbar .seg-item").all_inner_texts()
        check("Animation has its six tools", len(tabs) == 6, str(tabs))
        tab("Video → animated 3D model")
        labels = lambda: [x for x in page.locator(".ws .field label").all_inner_texts() if x.strip()]  # noqa: E731
        got = labels()
        check("animating a video asks which object and how to keep the motion",
              any("Which object" in x for x in got) and any("Animation as" in x for x in got), str(got))
        page.locator(".ws .field", has=page.locator("label", has_text="Result")).locator("select").select_option("gaussians")
        got = labels()
        check("an animated splat needs no skin, nor painting", not any("Animation as" in x or "Colours" in x for x in got), str(got))
        page.screenshot(path=str(SHOTS / "video-to-animated-3d.png"))
        nav("Video")
        tabs = page.locator(".subbar .seg-item").all_inner_texts()
        check("Video can cut a subject out", any("Cut a subject out of a video" in x for x in tabs), str(tabs))

        # ---------------------------------------------------------------- the prompt improver
        nav("Image Studio")
        tab("Text → Image")
        box = page.locator(".ws-left textarea.prompt").first
        improve = page.locator(".improve button", has_text="Improve now")
        check("Improve waits for an idea", improve.is_disabled())
        box.fill("a brass astrolabe")
        improve.click()
        page.wait_for_function("() => document.querySelector('.ws-left textarea.prompt').value.startsWith('[image]')", timeout=30_000)
        check("the improved prompt lands in the form", box.input_value() == "[image] a detailed version of: a brass astrolabe", box.input_value())
        check("what was assumed is shown", "evening light" in page.locator(".improve").inner_text())
        page.screenshot(path=str(SHOTS / "improve.png"))
        page.locator(".improve button", has_text="My own words again").click()
        check("one click brings my own words back", box.input_value() == "a brass astrolabe", box.input_value())
        opt = page.locator(".improve input[type=checkbox]")
        check("improving every time is optional and off", opt.count() == 1 and not opt.is_checked())
        opt.check()
        page.wait_for_timeout(600)
        open_tool("CAD Studio", "Text → CAD")
        check("and it stays off in every other tool", not page.locator(".improve input[type=checkbox]").is_checked())
        restart()
        open_tool("Image Studio", "Text → Image")
        check("the tick is remembered, also after a restart", page.locator(".improve input[type=checkbox]").is_checked())
        page.locator(".improve input[type=checkbox]").uncheck()
        page.wait_for_timeout(600)
        restart()
        open_tool("Image Studio", "Text → Image")
        check("and it can be switched off again", not page.locator(".improve input[type=checkbox]").is_checked())
        box.fill("a brass astrolabe")
        go = page.locator(".ws-right button", has_text="Start")
        page.wait_for_function("() => [...document.querySelectorAll('.ws-right button')].some(b => b.textContent.includes('Start') && !b.disabled)", timeout=10_000)
        check("the form can be started as it comes", go.is_enabled() and page.locator(".ws-right .callout.warn").count() == 0)
        page.locator(".ws .field", has=page.locator("label", has_text=re.compile("^Shape"))).locator("select").first.select_option("360")
        improve.click()
        page.wait_for_function("() => document.querySelector('.ws-left textarea.prompt').value.startsWith('[place]')", timeout=30_000)
        check("a 360° picture gets a description of a place", True)

        # ---------------------------------------------------------------- paint the part
        tab("Change part of a picture")
        paint = page.locator(".ws-left button", has_text="Paint the part")
        check("painting waits for the picture", paint.is_disabled())
        page.wait_for_function("p => !window.dispatchEvent(new CustomEvent('openlift-drop', {detail: [p], cancelable: true}))", arg=str(data / "photos" / "yard.png"))
        page.locator(".ws-left .previews img").first.wait_for(timeout=10_000)
        start = page.locator(".ws-right button", has_text="Start")
        check("Start waits until a part is painted or named", start.is_disabled())
        paint.click()
        canvas = page.locator(".painter canvas")
        canvas.wait_for(timeout=10_000)
        page.wait_for_timeout(300)
        b = canvas.bounding_box()
        page.mouse.move(b["x"] + b["width"] * 0.42, b["y"] + b["height"] * 0.55)
        page.mouse.down()
        for k in range(12):
            page.mouse.move(b["x"] + b["width"] * (0.42 + 0.015 * k), b["y"] + b["height"] * (0.55 + 0.01 * (k % 3)))
        page.mouse.up()
        page.locator(".painter .seg-item", has_text="Rectangle").click()
        page.mouse.move(b["x"] + b["width"] * 0.80, b["y"] + b["height"] * 0.10)
        page.mouse.down()
        page.mouse.move(b["x"] + b["width"] * 0.90, b["y"] + b["height"] * 0.30)
        page.mouse.up()
        page.screenshot(path=str(SHOTS / "painter.png"))
        page.keyboard.press("Control+z")              # the rectangle was a mistake
        page.locator(".painter button", has_text="Use it").click()
        page.locator(".painter").wait_for(state="detached", timeout=10_000)
        painted = sorted((data / "painted").glob("part-*.png"))
        check("the painted part is saved", len(painted) == 1, str(painted))
        if painted:
            w, h, spots = png_spots(page, painted[0], [(0.5, 0.56), (0.85, 0.2), (0.1, 0.1)])
            check("it has the picture's shape, white where painted, undo included", (w, h) == (1200, 800) and spots == [255, 0, 0], f"{w}×{h} {spots}")
        page.wait_for_function("() => [...document.querySelectorAll('.ws-right button')].some(b => b.textContent.includes('Start') && !b.disabled)", timeout=10_000)
        start.click()
        fig = page.locator(".gallery figure").first
        fig.wait_for(timeout=30_000)
        check("the result shows as a picture, not only as a file name", page.locator(".gallery figure").count() == 1)
        page.screenshot(path=str(SHOTS / "gallery.png"))

        # ---------------------------------------------------------------- before and after
        tab("Edit a picture")
        page.locator(".hist-strip .hcard").first.click()
        page.locator(".gallery figure").nth(1).wait_for(timeout=10_000)
        page.locator(".gallery figure").first.click()
        page.locator(".img-stage.cmp .split").wait_for(timeout=10_000)
        s = page.locator(".img-stage").bounding_box()
        page.mouse.move(s["x"] + s["width"] * 0.5, s["y"] + s["height"] * 0.3)
        page.mouse.down()
        page.mouse.move(s["x"] + s["width"] * 0.25, s["y"] + s["height"] * 0.3)
        page.mouse.up()
        left = page.locator(".split").evaluate("e => parseFloat(e.style.left)")
        check("before and after can be compared by dragging", 20 < left < 30, f"line at {left:.0f}%")
        page.screenshot(path=str(SHOTS / "before-after.png"))

        # ---------------------------------------------------------------- 3D: motion, animated model, inside a scene
        def view(label):
            nav("Viewer")
            sel = page.locator(".topbar select")
            opt = next(o for o in sel.locator("option").all_inner_texts() if label in o)
            sel.select_option(label=opt)
            page.locator(".viewer .hud .badge").first.wait_for(timeout=60_000)
            page.wait_for_timeout(1500)

        view("Motion 1")
        check("a BVH opens as a moving skeleton", "Body motion" in page.locator(".hud").inner_text(), page.locator(".hud").inner_text()[:120].replace("\n", " "))
        t1 = page.locator(".anim-bar span").last.inner_text()
        page.wait_for_timeout(700)
        t2 = page.locator(".anim-bar span").last.inner_text()
        check("the motion plays", t1 != t2, f"{t1} → {t2}")
        page.locator(".anim-bar button", has_text="Pause").click()
        t1 = page.locator(".anim-bar span").last.inner_text()
        page.wait_for_timeout(500)
        check("and can be paused", t1 == page.locator(".anim-bar span").last.inner_text(), t1)
        page.screenshot(path=str(SHOTS / "motion.png"))
        view("Box with 2 motions")
        clips = page.locator(".anim-bar select option").all_inner_texts()
        check("an animated model offers its clips", clips == ["turn", "slide"], str(clips))
        page.locator(".anim-bar select").select_option(label="slide")
        page.wait_for_timeout(400)
        page.screenshot(path=str(SHOTS / "animated.png"))
        for label, how in (("skin of 1,024 joints", "skin"), ("one morph target per frame", "morph targets")):
            view(label)
            t1 = page.locator(".anim-bar span").last.inner_text()
            page.wait_for_timeout(700)
            t2 = page.locator(".anim-bar span").last.inner_text()
            check(f"an ActionMeshV2 model plays ({how})", t1 != t2, f"{t1} → {t2}")
            page.screenshot(path=str(SHOTS / f"actionmesh-{how.split()[0]}.png"))
        view("360° place")
        check("a scene opens from the inside", "look around" in page.locator(".bottom").inner_text(), page.locator(".bottom").inner_text())
        mid = lambda: colour_at(page, 0.5, 0.5)  # noqa: E731
        c0 = mid()
        v = page.locator(".viewer canvas").bounding_box()
        page.mouse.move(v["x"] + v["width"] * 0.7, v["y"] + v["height"] * 0.5)
        page.mouse.down()
        for k in range(20):
            page.mouse.move(v["x"] + v["width"] * (0.7 - 0.025 * k), v["y"] + v["height"] * 0.5)
        page.mouse.up()
        page.wait_for_timeout(600)
        c1 = mid()
        check("dragging looks around", c0 != c1, f"{c0} → {c1}")
        page.screenshot(path=str(SHOTS / "inside.png"))

        # ---------------------------------------------------------------- storyboard back into the film tool
        nav("Animation")
        tab("Story → Animated film")
        page.locator(".hist-strip .hcard").first.click()
        page.locator(".artifact button", has_text="Send to").first.click()
        page.locator(".menu-item", has_text="Go on with this storyboard").click()
        chip = page.locator(".ws-left .file-chip").first
        chip.wait_for(timeout=10_000)
        check("a storyboard goes back into the film tool", chip.inner_text().rstrip("\u200e").strip().endswith("film"), chip.inner_text())

        open_tool("3D Studio", "true to the picture")
        for name in ("side", "front"):                   # added in the wrong order
            page.wait_for_function("p => !window.dispatchEvent(new CustomEvent('openlift-drop', {detail: [p], cancelable: true}))",
                                   arg=str(data / "photos" / f"{name}.png"))
        page.locator(".ws-left .previews figcaption").nth(1).wait_for(timeout=10_000)
        caps = page.locator(".ws-left .previews figcaption").all_inner_texts()
        check("several pictures say which view each one is", caps == ["Front", "Right side"], str(caps))
        page.locator(".ws-left .file-chip").nth(1).get_by_role("button", name="Move earlier").click()
        first = page.locator(".ws-left .file-chip").first.inner_text()
        check("and the front can be moved first", "front.png" in first, first)
        page.locator(".ws .field", has=page.locator("label", has_text="The other pictures show")).locator("select").select_option("back")
        caps = page.locator(".ws-left .previews figcaption").all_inner_texts()
        check("the labels follow the chosen views", caps == ["Front", "Back"], str(caps))
        page.screenshot(path=str(SHOTS / "views.png"))

        nav("Engines")
        page.locator(".content .card h3", has_text="PartCrafter").wait_for(timeout=10_000)
        card = page.locator(".content .card", has=page.locator("h3", has_text="PartCrafter")).last
        check("a layered engine says what it is built on", "built on" in card.inner_text(), card.inner_text()[:200].replace("\n", " "))
        check("images and video have their own section", page.locator(".section-title", has_text="Images and video").count() == 1)
        nav("Home")
        page.locator(".tpl").first.wait_for(timeout=10_000)
        page.screenshot(path=str(SHOTS / "home.png"), full_page=False)
        check("no page errors", not errs, "; ".join(errs[:3]))
        browser.close()
    passed = sum(ok for _, ok in results)
    print(f"\n{passed}/{len(results)} checks passed; screenshots in {SHOTS}")
    return 0 if passed == len(results) else 1


def png_spots(page, path: Path, spots) -> tuple[int, int, list[int]]:
    """Size and brightness of a PNG at some places, read by the browser (this Python may lack Pillow)."""
    import base64
    return tuple(page.evaluate("""async ([b, spots]) => {
        const i = new Image(); i.src = 'data:image/png;base64,' + b; await i.decode();
        const c = document.createElement('canvas'); c.width = i.width; c.height = i.height; const g = c.getContext('2d'); g.drawImage(i, 0, 0);
        return [i.width, i.height, spots.map(([x, y]) => g.getImageData(Math.floor(x * i.width), Math.floor(y * i.height), 1, 1).data[0])];
    }""", [base64.b64encode(path.read_bytes()).decode(), spots]))


def colour_at(page, x: float, y: float) -> str:
    """The rough colour of the 3D view at a place, from a screenshot."""
    import base64
    b = page.locator(".viewer canvas").bounding_box()
    shot = page.screenshot(clip={"x": b["x"] + b["width"] * x - 4, "y": b["y"] + b["height"] * y - 4, "width": 8, "height": 8})
    r = page.evaluate("""async b => { const i = new Image(); i.src = 'data:image/png;base64,' + b; await i.decode();
        const c = document.createElement('canvas'); c.width = c.height = 1; const g = c.getContext('2d'); g.drawImage(i, 0, 0, 1, 1); return [...g.getImageData(0,0,1,1).data].slice(0,3) }""",
                      base64.b64encode(shot).decode())
    return ",".join(str(round(v / 40)) for v in r)


if __name__ == "__main__":
    where = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/ol-studio")
    if len(sys.argv) >= 2 and sys.argv[1] == "prepare":
        prepare(where)
        sys.exit(0)
    if len(sys.argv) >= 4 and sys.argv[1] == "add":          # its results into another data folder, for app_webdriver.py
        to = Path(sys.argv[3])
        shutil.copytree(where / "photos", to / "photos", dirs_exist_ok=True)
        for job in (where / "jobs").glob("20261222-100[0-4]00-*"):
            shutil.copytree(job, to / "jobs" / job.name, dirs_exist_ok=True)
            for f in (to / "jobs" / job.name).rglob("*.json"):
                f.write_text(f.read_text("utf-8").replace(str(where), str(to)), "utf-8")
        sys.exit(0)
    if len(sys.argv) >= 2 and sys.argv[1] == "engines":      # with the worker's own Python
        sys.path[:0] = [str(ROOT / "worker"), str(ROOT / "worker" / "tests")]
        engines(where)
        sys.exit(0)
    sys.exit(run(where))
