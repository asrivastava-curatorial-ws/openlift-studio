"""Video → animated 3D model with Meta's ActionMeshV2 (FAIR Noncommercial Research License), unmodified.

Environment: actionmesh (a thin layer over triposg). Follows ActionMeshV2's own inference/video_to_4d.py: the frames are
read, the subject gets a mask (its own alpha after "Which object", else RMBG-1.4 as upstream), all frames are cropped
with one box (video.preprocess_frames), then ActionMeshV2.from_pretrained(...).animate(frames, asset) and
animation.save(...). Here the frames are read with ffmpeg at the chosen rate and at most 1280 px, so that long or 4K
videos fit in memory.

Inputs: video (a video file or a folder of frames; or frames_dir / video_path from an earlier step), asset (optional:
a GLB/OBJ mesh or a 3DGS PLY, upright and posed like the first frame).
Params: representation (mesh | gaussians), glb_format (skinned | morph), start, seconds, rate (auto | fps), splat_up
(auto | -Y | +Y: the up axis of your own splat),
detail (faces of a generated mesh), save_frames, seed, low_vram (auto | on | off), animate_made (animate the model an
earlier step made, outputs.mesh_path, instead of generating one).

OpenLift's splats are stored with −Y up (the 3DGS convention); ActionMeshV2 reads and writes Y-up splats. Splats are
turned by 180° about X on the way in and out, spherical harmonics included, so the result matches the library.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import _audio
import _ol

MAX_SIDE = 1024                               # the subject's square crop is at most this big; DINOv2 sees much less
WINDOW = 16                                   # ActionMeshV2Config.window_size: frames generated at a time
MAX_SECONDS = 60                              # frames are held in memory: a minute at 30 fps is about 2 GB
# Real spherical harmonics (3DGS order) under (x, y, z) → (x, −y, −z): each basis polynomial x^a y^b z^c changes sign
# with (−1)^(b + c). Degrees 1, 2, 3.
SH_FLIP = (-1, -1, 1,  -1, 1, 1, -1, 1,  -1, 1, -1, -1, 1, -1, 1)


# ----------------------------------------------------------------------------- splats: −Y up ↔ Y up
def flip_splat(src: Path, dst: Path) -> int:
    """Turn a 3DGS PLY by 180° about X (its own inverse). Returns the number of Gaussians."""
    import numpy as np
    g = _ol.read_ply_gaussians(Path(src))
    means = g["means"] * np.array([1.0, -1.0, -1.0], np.float32)
    w, x, y, z = (g["quats"][:, i] for i in range(4))
    quats = np.stack([-x, w, -z, y], 1)                       # (0, 1, 0, 0) ⊗ q: the turn, then the Gaussian's own
    shn = g["shN"]
    if shn.shape[1]:
        shn = shn * np.array(SH_FLIP[:shn.shape[1]], np.float32)[None, :, None]
    return _ol.write_ply_gaussians(Path(dst), means, g["scales"], quats, g["opacities"], g["sh0"],
                                   shn if shn.shape[1] else None)


# ----------------------------------------------------------------------------- frames
def probe(path: Path) -> dict:
    """width, height, fps and seconds of a video file, from ffmpeg."""
    r = subprocess.run([_audio.ffmpeg(), "-hide_banner", "-i", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    t = r.stderr.decode("utf-8", "replace")
    v = re.search(r"Stream #[^\n]*Video:[^\n]*", t)
    size = re.search(r"[ ,](\d{2,5})x(\d{2,5})[ ,\[]", v.group(0)) if v else None
    if not size:
        _ol.fail(f"{path.name} has no picture that ffmpeg can read.")
    fps = re.search(r"([\d.]+) (?:fps|tbr)", v.group(0))
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", t)
    w, h = int(size.group(1)), int(size.group(2))
    if re.search(r"rotation of -?(90|270)", t):
        w, h = h, w
    return {"width": w, "height": h, "fps": float(fps.group(1)) if fps else 25.0,
            "seconds": int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3)) if dur else 0.0}


def target_rate(rate, fps: float) -> float:
    """Frames per second to read: the video's own up to 30 ("auto"), or the chosen rate, never above the video's."""
    if str(rate or "auto") in ("", "auto", "0"):
        return min(fps, 30.0)
    return max(1.0, min(float(rate), fps))


def read_video(path: Path, start: float, seconds: float, rate) -> tuple[list, float]:
    """RGBA frames (alpha opaque, as cv2's in upstream) at the target rate, longest side at most MAX_SIDE."""
    import numpy as np
    from PIL import Image
    info = probe(path)
    fps = target_rate(rate, info["fps"])
    s = min(1.0, MAX_SIDE / max(info["width"], info["height"]))
    w, h = max(2, round(info["width"] * s / 2) * 2), max(2, round(info["height"] * s / 2) * 2)
    cmd = [_audio.ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    if seconds > 0:
        cmd += ["-t", f"{seconds:.3f}"]
    proc = subprocess.Popen([*cmd, "-i", str(path), "-vf", f"fps={fps:g},scale={w}:{h}:flags=lanczos", "-f", "rawvideo",
                             "-pix_fmt", "rgba", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    out = []
    try:
        while True:
            b = proc.stdout.read(w * h * 4)
            if len(b) < w * h * 4:
                break
            out.append(Image.fromarray(np.frombuffer(b, np.uint8).reshape(h, w, 4).copy(), "RGBA"))
    finally:
        proc.kill()
        proc.wait()
    return out, fps


def read_folder(path: Path, start: float, seconds: float, rate, own_fps: float) -> tuple[list, float]:
    """Frames of a folder, in ActionMeshV2's own order (load_frames), from ``start`` for ``seconds``."""
    from actionmeshv2.video import load_frames
    from PIL import Image
    fps = target_rate(rate, own_fps)
    stride = max(1, round(own_fps / fps))
    first = round(start * own_fps)
    count = round(seconds * own_fps / stride) if seconds > 0 else None
    frames = load_frames(str(path), first, stride, count)
    big = max(frames[0].size)
    if big > MAX_SIDE:
        s = MAX_SIDE / big
        frames = [f.resize((round(f.width * s), round(f.height * s)), Image.Resampling.LANCZOS) for f in frames]
    return frames, own_fps / stride


def contact_sheet(frames: list, path: Path) -> None:
    """What the model saw: four of the prepared squares on white."""
    from actionmeshv2.video import on_white
    from PIL import Image
    picks = sorted({0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1})
    side = 384
    sheet = Image.new("RGB", (side * len(picks), side), "white")
    for k, i in enumerate(picks):
        sheet.paste(on_white(frames[i]).resize((side, side), Image.Resampling.LANCZOS), (side * k, 0))
    sheet.save(path)


# ----------------------------------------------------------------------------- your own model
COMPRESSED = ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression")
READ_BY_TRIMESH = (".glb", ".gltf", ".obj", ".stl", ".ply", ".off")


def glb_json(path: Path) -> dict:
    import struct
    with open(path, "rb") as f:
        head = f.read(20)
        if head[:4] != b"glTF":
            return {}
        return json.loads(f.read(struct.unpack("<I", head[12:16])[0]))


def prepared_mesh(src: Path, into: Path) -> Path:
    """A mesh ActionMeshV2 can animate (representations/mesh/export.check_glb): one mesh with one primitive, no
    transform, no required extension, no animation. Anything else trimesh reads is made into one first: OpenLift's own
    GLBs (WebP textures), scenes of several parts, STL, PLY and OFF meshes."""
    from actionmeshv2.representations.mesh.representation import check_mesh_file
    ext = src.suffix.lower()
    if ext not in READ_BY_TRIMESH:
        _ol.fail(f"{src.name}: export the model as GLB or OBJ first (FBX, VRM and Blender files are not read here).")
    why = f"{ext[1:].upper()} is converted to GLB"
    if ext in (".glb", ".obj"):
        try:
            check_mesh_file(str(src))
            return src
        except ValueError as e:
            why = str(e)
    if ext == ".glb" and set(glb_json(src).get("extensionsRequired") or []) & set(COMPRESSED):
        _ol.fail(f"{src.name} is compressed (Draco or meshopt), which ActionMeshV2 cannot read. Use the uncompressed "
                 "model.glb of the job that made it, or export it again without compression.")
    import trimesh
    mesh = trimesh.load(str(src), force="mesh", process=False)
    if not len(getattr(mesh, "faces", [])):
        _ol.fail(f"{src.name} holds no mesh that could be animated.")
    out = into / f"{src.stem}-for-actionmesh.glb"
    mesh.export(out)
    check_mesh_file(str(out))
    if "extension" not in why and ext == ".glb":
        _ol.warn(f"{src.name} was made into one mesh first ({why.split(':')[0].strip()}); its materials may be simpler.")
    return out


# ----------------------------------------------------------------------------- progress
class Bar:
    """Stands in for tqdm in ActionMeshV2's pipeline: the motion is the long part."""

    def __init__(self, iterable=None, *a, total=None, desc="", disable=False, **k):
        self.iterable, self.total, self.n, self.desc = iterable, total or 1, 0, desc

    def update(self, n=1):
        self.n += n
        if self.desc.startswith("Motion"):
            _ol.progress(0.36 + 0.5 * min(1.0, self.n / self.total), f"Motion: frame {min(self.n, self.total)} of {self.total}")

    def close(self):
        pass

    def __iter__(self):
        for item in self.iterable if self.iterable is not None else ():
            yield item
            self.update(1)


# ActionMeshV2 logs a stage when it ends: (its start, progress then, what comes next)
STAGES = (("Loading the motion", 0.16, "Preparing the model"), ("Reference generated", 0.30, "Splitting the model into nodes"),
          ("Factorization", 0.33, "Reading the movement in the video"), ("Video features", 0.36, "Generating the motion"),
          ("Node sequence", 0.86, "Moving the model"), ("Animated asset", 0.95, "Saving"))


def watch_log() -> None:
    import logging

    class Forward(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            _ol.log(f"[ActionMeshV2] {msg}")
            for start, at, then in STAGES:
                if msg.startswith(start):
                    _ol.progress(at, then)

    log = logging.getLogger("actionmeshv2")
    log.handlers[:] = [Forward()]
    log.setLevel(logging.INFO)
    log.propagate = False


# ----------------------------------------------------------------------------- main
def main() -> None:
    spec = _ol.load_spec()
    p, models = spec.params, spec.get("models") or {}
    rep = str(p.get("representation") or "mesh")
    sys.path.insert(0, str(spec.src / "ActionMeshV2"))
    sys.path.insert(1, str(spec.src / "TripoSG"))
    if rep == "gaussians":
        for name in ("TripoSplat", "TripoSplat-Training"):
            if not (spec.src / name).is_dir():
                _ol.fail("Animated splats need TripoSplat's sources, which were not installed: reinstall ActionMeshV2 in "
                         "Engines.")
            sys.path.insert(2, str(spec.src / name))
        import importlib.util
        if importlib.util.find_spec("gsplat") is None:
            _ol.fail("Animated splats need gsplat, which is compiled when ActionMeshV2 is installed, and it did not build "
                     "on this PC: see the install log in Engines. Animated meshes work without it.")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    device = str(p.get("device") or ("cuda" if torch.cuda.is_available() else ""))
    if not device:
        _ol.fail("ActionMeshV2 needs an NVIDIA GPU with CUDA.")

    from actionmeshv2 import pipeline as amp
    from actionmeshv2.models import flow
    from actionmeshv2.pipeline import ActionMeshV2
    from actionmeshv2.video import BackgroundRemover, has_valid_alpha, preprocess_frames
    amp.tqdm = Bar
    flow.tqdm = lambda it, *a, **k: it                       # 15 flow steps per window: the frame count says enough
    watch_log()

    # frames
    start, seconds = max(0.0, float(p.get("start") or 0)), max(0.0, float(p.get("seconds") or 0))
    seconds = min(seconds or MAX_SECONDS, MAX_SECONDS)
    made = spec.outputs.get("frames_dir") or spec.outputs.get("video_path")
    src = Path(made) if made else next(iter(spec.input_list("video")), None)
    if src is None:
        _ol.fail("Add a video first.")
    _ol.progress(0.02, f"Reading {src.name}")
    begin, length = (0.0, MAX_SECONDS) if made else (start, seconds)      # an earlier step already chose the stretch
    if src.is_dir():
        own = float(spec.outputs.get("fps") or p.get("folder_fps") or 24)
        frames, fps = read_folder(src, begin, length, p.get("rate"), own)
    else:
        frames, fps = read_video(src, begin, length, p.get("rate"))
    if len(frames) > MAX_SECONDS * fps + 1:
        _ol.warn(f"Only the first {MAX_SECONDS} seconds are animated ({len(frames)} frames were given).")
        frames = frames[:int(MAX_SECONDS * fps)]
    if len(frames) < WINDOW:
        _ol.fail(f"ActionMeshV2 needs at least {WINDOW} frames; {len(frames)} were read. Choose a longer stretch of the "
                 "video, or a higher frame rate.")
    _ol.metric("frames", len(frames))
    _ol.metric("frame rate", f"{fps:g} fps")

    asset = next(iter(spec.input_list("asset")), None)
    if asset is None and p.get("animate_made") and spec.outputs.get("mesh_path"):
        asset = Path(spec.outputs["mesh_path"])                 # the coloured model made from the first frame
    masked = sum(has_valid_alpha(f) for f in frames)
    if masked < len(frames):
        if not models.get("rmbg14"):
            _ol.fail("Frames without a cut-out need RMBG-1.4: install ActionMeshV2's default models in Engines.")
        _ol.progress(0.04, "Finding the subject in every frame" if not masked else "Finding the subject where it is not cut out")
        if masked == 0:
            _ol.log("No cut-out given: RMBG-1.4 handles plain backgrounds only. For busy videos, use ‘Which object’.")
        remover = BackgroundRemover(device, models["rmbg14"])
    else:
        remover = lambda f: f  # noqa: E731
    try:
        frames = preprocess_frames(frames, remover)
    except ValueError as e:
        _ol.fail(f"The subject could not be cut out of every frame ({e}). Use ‘Which object’ with its name.")
    del remover
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    od = spec.out_dir()
    contact_sheet(frames, od / "frames_prepared.png")
    _ol.artifact("image", od / "frames_prepared.png", "What the model saw (first, ⅓, ⅔, last frame)")

    # your own model
    if asset is not None:
        if rep == "gaussians":
            if asset.suffix.lower() != ".ply":
                _ol.fail("Animated splats start from a splat (.ply). For a GLB or OBJ, choose ‘Mesh’.")
            up = str(p.get("splat_up") or "auto")
            if up == "auto":                                   # as the job that made it says, else as 3DGS training writes
                up = str(((spec.get("input_meta") or {}).get(str(asset)) or {}).get("up") or "-Y")
            if up.lstrip("+") not in ("Y", "-Y"):
                _ol.fail(f"{asset.name} has {up} up; ActionMeshV2 needs a splat that stands on Y (up or down). Turn it "
                         "upright first.")
            if up == "-Y":
                yup = spec.step_dir / f"{asset.stem}-y-up.ply"
                flip_splat(asset, yup)
                asset = yup
        else:
            if asset.suffix.lower() == ".ply" and _ol.is_splat_ply(asset):
                _ol.fail(f"{asset.name} is a Gaussian splat: choose ‘Animated Gaussian splat’ as the result.")
            asset = prepared_mesh(asset, spec.step_dir)

    # models
    low = str(p.get("low_vram") or "auto")
    if low == "auto":
        low = device.startswith("cuda") and torch.cuda.get_device_properties(0).total_memory < 23.5 * 1024**3
    else:
        low = low == "on"
    weights = models.get("actionmesh-gaussians" if rep == "gaussians" else "actionmesh-mesh")
    backbone = models.get("triposplat-animate" if rep == "gaussians" else "triposg")
    if not weights or not backbone or not models.get("dinov2-large"):
        _ol.fail("Some of ActionMeshV2's weights are missing: open Engines → ActionMeshV2 and download "
                 + ("the Gaussian splat set." if rep == "gaussians" else "its default models."))
    config = {"seed": int(p.get("seed", 42)), "low_vram": bool(low)}
    if rep == "mesh" and asset is None:
        from actionmeshv2.representations.mesh.representation import MeshConfig
        config["mesh"] = MeshConfig(face_decimation=int(p.get("detail") or 100_000))
    _ol.progress(0.06, "Loading ActionMeshV2" + (" (in parts: less GPU memory, slower)" if low else ""))
    t0 = time.time()
    amv2 = ActionMeshV2.from_pretrained(weights, representation=rep, dinov2=models["dinov2-large"],
                                        triposg=backbone if rep == "mesh" else "VAST-AI/TripoSG",
                                        triposplat=backbone if rep == "gaussians" else "VAST-AI/TripoSplat",
                                        device=device, verbose=True, **config)
    try:
        amv2.load_models(generate=asset is None)
        animation = amv2.animate(frames, str(asset) if asset else None)
    except torch.cuda.OutOfMemoryError:
        _ol.fail("The GPU ran out of memory. Set ‘Use less GPU memory’ to On, or animate a shorter or lower-rate stretch.")
    except ModuleNotFoundError as e:
        what = {"diso": "TripoSG's surface extraction (diso), built with the TripoSG engine",
                "gsplat": "gsplat, built with ActionMeshV2"}.get(e.name or "", e.name)
        _ol.fail(f"{what} is missing from this PC's install: reinstall the engine in Engines and read its log.")
    except ValueError as e:                                 # ActionMeshV2's own checks of frames and models
        _ol.fail(f"ActionMeshV2 could not use this: {e}")
    _ol.metric("seconds", round(time.time() - t0, 1))

    # results
    if rep == "gaussians":
        animation.save(str(od))
        folder = od / "gaussians"
        names = sorted(q.name for q in folder.glob("frame_*.ply"))
        for name in names:                                    # back to the library's −Y up
            flip_splat(folder / name, folder / name)
        seq = folder / "sequence.json"
        seq.write_text(json.dumps({"format": "openlift-4dgs-sequence/1", "frames": names, "fps": round(fps, 3),
                                   "up": "-Y", "source": "ActionMeshV2"}, indent=1))
        _ol.artifact("splat4d", seq, f"Animated splat ({len(names)} frames, {fps:g} fps)", frames=len(names), up="-Y")
        _ol.artifact("splat", folder / names[0], "First frame (splat)", up="-Y")
        _ol.output("sequence_json", str(seq))
    else:
        fmt = str(p.get("glb_format") or "skinned")
        animation.save(str(od), fps=fps, save_frames=bool(p.get("save_frames")), glb_format=fmt)
        glb = od / "animated.glb"
        joints = len((glb_json(glb).get("skins") or [{}])[0].get("joints", []))
        how = f"skin of {joints:,} joints" if fmt == "skinned" else "one morph target per frame"
        _ol.artifact("mesh", glb, f"Animated model ({len(frames)} frames, {fps:g} fps, {how})", animated=True)
        if asset is None:                                      # generated: its shape on its own, for printing or painting
            rest = od / "model_at_rest.glb"
            _ol.export_glb(animation.mesh, rest)
            _ol.artifact("mesh", rest, "The generated model at rest (first frame)", up="+Y")
        if p.get("save_frames"):
            _ol.artifact("folder", od / "frames", "Every frame as its own GLB")
        _ol.output("animated_glb", str(glb))
    nodes = od / "nodes.npz"
    if nodes.exists():
        _ol.artifact("file", nodes, "Motion of the 128 deformation nodes (nodes.npz)")
    _ol.progress(1.0, f"{len(frames)} frames animated")


if __name__ == "__main__":
    main()
