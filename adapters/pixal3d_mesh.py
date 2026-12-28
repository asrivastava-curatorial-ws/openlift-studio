"""One to four pictures → PBR-textured GLB that follows the pictures pixel by pixel, with Tencent ARC's Pixal3D (MIT),
unmodified.

Environment: pixal3d (a thin layer over trellis2). One picture follows Pixal3D's own inference.py: the background is
removed, MoGe-2 works out the camera of the photo, then Pixal3DImageTo3DPipeline.run(...) and o_voxel.postprocess.to_glb.
Two to four pictures follow inference_mv.py: Pixal3DMVImageTo3DPipeline (pipeline_mv.json, its own weights) with the
pictures as an orbit around the object, the first one the front. The cameras of that orbit are made here: the same lens
and distance as the front picture, turned by ``view_angles``; every picture is framed so the object has the height it
has in the front one.
Runtime-only adjustments: local weights instead of Hugging Face names, the NAF upsampler without its compiled
dependency (_naf.py), and a progress hook around the sampler. Outputs: mesh_path (GLB)
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import _ol

SIZES = {"1024": "1024_cascade", "1536": "1536_cascade"}
ORBITS = {"right": (0, 90, 180, 270), "left": (0, 270, 180, 90), "back": (0, 180)}


def camera_to_world(azimuth: float, distance: float):
    """Pixal3D's orbit convention (assets/mv_images/example): Z up, the front camera at (0, −d, 0) looking at the object,
    azimuth 90° = the camera at +X, i.e. a quarter of the way round to the right of someone facing the front."""
    import numpy as np
    a = math.radians(azimuth)
    eye = np.array([math.sin(a), -math.cos(a), 0.0]) * distance
    back = eye / distance                      # the camera looks along its −Z, so +Z points away from the object
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, back)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up, back, eye
    return m


def frame_views(rgba: list, margin: float = 1.1, side: int = 1024) -> tuple[list, list[str]]:
    """Square crops on black for every picture. The first is framed as Pixal3D's preprocess_image frames one picture;
    the others get the same object height and vertical place, because at eye level the object is equally tall from
    every side (and wider or narrower). Returns the RGBA crops and notes for the user."""
    import numpy as np
    from PIL import Image
    boxes = []
    for im in rgba:
        a = np.asarray(im)[:, :, 3]
        ys, xs = np.nonzero(a > 0.8 * 255)
        if len(xs) == 0:
            raise ValueError("no object")
        boxes.append((xs.min(), ys.min(), xs.max(), ys.max()))
    x0, y0, x1, y1 = boxes[0]
    size0 = int(max(x1 - x0, y1 - y0) * margin)
    share = (y1 - y0) / max(size0, 1)          # how much of the frame the object's height fills
    out, notes = [], []
    for k, (im, (x0, y0, x1, y1)) in enumerate(zip(rgba, boxes)):
        size = size0 if k == 0 else int((y1 - y0) / max(share, 1e-6))
        if k and (x1 - x0) * 1.02 > size:          # wider from the side than the frame of the front allows
            wide = int((x1 - x0) * 1.05)
            if wide > 1.15 * size:
                notes.append(f"Picture {k + 1} had to be made {100 - round(100 * size / wide)}% smaller than the front "
                             "one to fit, so the model may come out uneven. Photos from the same height and distance, "
                             "with the object filling less of the picture, work best.")
            size = wide
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        box = (int(cx - size / 2), int(cy - size / 2), int(cx - size / 2) + size, int(cy - size / 2) + size)
        crop = im.crop(box).resize((side, side), Image.Resampling.LANCZOS)
        out.append(crop)
    return out, notes


def combined(folders: list, into: Path) -> Path:
    """One folder with the files of several: the multi-view weights beside the shared decoders. Both come from the same
    Hugging Face snapshot, which is then used as it is."""
    have = [Path(f) for f in folders if f]
    files = {q.relative_to(f) for f in have for q in [*f.glob("*.json"), *(f / "ckpts").glob("*")]}
    for f in have:
        if all((f / rel).exists() for rel in files):
            return f
    (into / "ckpts").mkdir(parents=True, exist_ok=True)
    for f in have:
        for q in [*f.glob("*.json"), *(f / "ckpts").glob("*")]:
            dst = into / q.relative_to(f)
            if not dst.exists() and not dst.is_symlink():
                dst.symlink_to(q.resolve())
    return into


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    for name in ("Pixal3D", "MoGe", "utils3d-moge"):
        if not (spec.src / name).exists():
            _ol.fail(f"The {name} source is missing; install the Pixal3D engine again.")
        sys.path.insert(0, str(spec.src / name))
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["FLEX_GEMM_AUTOTUNE_CACHE_PATH"] = str(spec.step_dir / "autotune_cache.json")
    try:
        import flash_attn  # noqa: F401
        os.environ.setdefault("ATTN_BACKEND", "flash_attn")
    except ImportError:
        os.environ.setdefault("ATTN_BACKEND", "xformers")
    import torch
    if not torch.cuda.is_available():
        _ol.fail("PyTorch cannot see a CUDA GPU.")
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    low = vram < 22
    size = str(p.get("resolution", "1024"))
    if size == "1536" and low:
        _ol.warn(f"1536 needs about 24 GB of GPU memory; this GPU has {vram:.0f} GB. Making it at 1024.")
        size = "1024"
    models = spec["models"]

    import numpy as np
    from PIL import Image

    import _naf
    import o_voxel
    import pixal3d.pipelines.samplers.flow_euler as flow_euler
    from pixal3d.pipelines import Pixal3DImageTo3DPipeline
    from pixal3d.pipelines import rembg as rembg_mod
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjFeatureExtractor

    srcs = spec.pictures()
    many = len(srcs) > 1
    if len(srcs) > 4:
        _ol.fail(f"Pixal3D takes up to four pictures of one object; {len(srcs)} were given.")
    angles = ORBITS.get(str(p.get("view_angles", "right")), ORBITS["right"])
    if many and len(srcs) > len(angles):
        _ol.fail("“Front and back” takes two pictures. For more, choose quarter turns.")
    if many:
        from pixal3d.pipelines import Pixal3DMVImageTo3DPipeline
        from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjMultiViewFeatureExtractor

    matting = models.get("birefnet") or "ZhengPeng7/BiRefNet"
    Base = rembg_mod.BiRefNet

    class LocalMatting(Base):  # type: ignore[misc, valid-type]
        def __init__(self, model_name: str = "", **kw):
            super().__init__(model_name=matting)
    rembg_mod.BiRefNet = LocalMatting

    stage = {"i": 0}
    orig_tqdm = flow_euler.tqdm

    def tracked(iterable, desc="Sampling", disable=False, **kw):
        items = list(iterable)
        stage["i"] += 1
        k0 = min(stage["i"] - 1, 3)
        for k, item in enumerate(items):
            _ol.progress(0.2 + 0.56 * (k0 + (k + 1) / max(len(items), 1)) / 4, f"{desc} ({stage['i']}/4) step {k + 1}/{len(items)}")
            yield item
    flow_euler.tqdm = tracked

    _ol.progress(0.02, "Loading Pixal3D")
    t0 = time.monotonic()
    if many:
        if not models.get("pixal3d-mv"):
            _ol.fail("Several pictures need Pixal3D's multi-view weights: Engines → Pixal3D → “Pixal3D multi-view”.")
        folder = combined([models["pixal3d-mv"], models["pixal3d"]], spec.step_dir / "weights")
        pipe = Pixal3DMVImageTo3DPipeline.from_pretrained(str(folder), "pipeline_mv.json")
    else:
        pipe = Pixal3DImageTo3DPipeline.from_pretrained(models["pixal3d"])
    dino = models["dinov3-vitl16"]
    cond = {"ss": (512, 16, None), "shape_512": (512, 32, 512), "shape_1024": (1024, 64, 512), "tex_1024": (1024, 64, 1024)}
    nf = Path(models["naf"])
    naf = _naf.load(spec.src / "NAF", nf if nf.is_file() else next(nf.rglob("*.pth")))
    for name, (px, grid, up) in cond.items():
        kw = {"use_naf_upsample": True, "naf_target_size": up} if up else {}
        if many:
            net = DinoV3ProjMultiViewFeatureExtractor(model_name=dino, image_size=px, grid_resolution=grid,
                                                      multiview_fusion="average", **kw)
        else:
            net = DinoV3ProjFeatureExtractor(model_name=dino, image_size=px, grid_resolution=grid, **kw)
        net.eval()
        if up:
            net.naf_model = naf
        setattr(pipe, f"image_cond_model_{name}", net)
    pipe.low_vram = low
    if low:
        pipe._device = torch.device("cuda")
    else:
        pipe.cuda()
        for name in cond:
            getattr(pipe, f"image_cond_model_{name}").cuda()
    _ol.log(f"Loaded in {time.monotonic() - t0:.0f}s ({'one part at a time on the GPU' if low else 'all on the GPU'}, {os.environ['ATTN_BACKEND']})")

    src = srcs[0]
    od = spec.out_dir()
    if many:
        _ol.progress(0.12, f"Removing the background of {len(srcs)} pictures")

        def matte(path):
            im = Image.open(path)
            im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            if im.mode == "RGBA" and not np.all(np.asarray(im)[:, :, 3] == 255):
                return im
            if low:
                pipe.rembg_model.to(pipe.device)
            out = pipe.rembg_model(im.convert("RGB")).convert("RGBA")
            if low:
                pipe.rembg_model.cpu()
            return out
        try:
            crops, notes = frame_views([matte(x) for x in srcs])
        except ValueError:
            _ol.fail("No object was found in one of the pictures. Use photos of one object on a plain background.")
        for n in notes:
            _ol.warn(n)
        black = [Image.composite(c.convert("RGB"), Image.new("RGB", c.size), c.getchannel("A")) for c in crops]
        ready = black[0]
        strip = Image.new("RGB", (512 * len(black), 512))
        for k, b in enumerate(black):
            strip.paste(b.resize((512, 512), Image.Resampling.LANCZOS), (512 * k, 0))
        cut = od / "views_prepared.png"
        strip.save(cut)
        _ol.artifact("image", cut, f"Prepared views ({', '.join(f'{a}°' for a in angles[:len(srcs)])})")
    else:
        _ol.progress(0.12, "Removing the background")
        ready = pipe.preprocess_image(Image.open(src))
        cut = od / "input_prepared.png"
        ready.save(cut)
        _ol.artifact("image", cut, "Prepared input")

    # the camera of the photo, as in Pixal3D's inference.py
    fov = float(p.get("fov") or 0)
    if fov > 0:
        angle = math.radians(fov)
    else:
        _ol.progress(0.15, "Working out the camera of the photo")
        from moge.model.v2 import MoGeModel
        f = models["moge2"]
        moge = MoGeModel.from_pretrained(os.path.join(f, "model.pt") if os.path.isdir(f) else f).to("cuda").eval()
        rgb = ready.convert("RGB")
        x = torch.from_numpy(np.array(rgb).astype(np.float32) / 255.0).permute(2, 0, 1).to("cuda")
        with torch.no_grad():
            fx = float(moge.infer(x)["intrinsics"].squeeze().cpu().numpy()[0, 0]) * rgb.width
        angle = 2 * math.atan(rgb.width / (2 * fx))
        del moge
        torch.cuda.empty_cache()
    half = 512 / 2
    focal = 16.0 / math.tan(angle / 2) * 512 / 32.0
    # grid point (−1, 0, 0) must land on the left edge of the picture
    distance = focal * (-0.5) / (0 - half)
    camera = {"camera_angle_x": angle, "distance": distance, "mesh_scale": 1.0}
    _ol.log(f"Camera: {math.degrees(angle):.1f}° field of view, distance {distance:.3f}")

    seed = int(p.get("seed", 42))
    torch.manual_seed(seed)

    def sampler(strength, rescale, t):
        return {"steps": int(p.get("steps", 12)), "guidance_strength": strength, "guidance_rescale": rescale, "rescale_t": t}
    common = dict(seed=seed, sparse_structure_sampler_params=sampler(7.5, 0.7, 5.0),
                  shape_slat_sampler_params=sampler(7.5, 0.5, 3.0), tex_slat_sampler_params=sampler(1.0, 0.0, 3.0),
                  return_latent=True, pipeline_type=SIZES[size], max_num_tokens=49152)
    try:
        if many:
            def tensor(im, px):        # as inference_mv.to_cond_tensor: LANCZOS, premultiplied by alpha
                im = im.resize((px, px), Image.Resampling.LANCZOS)
                a = torch.tensor(np.array(im.getchannel(3))).float() / 255.0
                return torch.tensor(np.array(im.convert("RGB"))).permute(2, 0, 1).float() / 255.0 * a.unsqueeze(0)
            v = len(crops)
            views = {
                "images": {px: torch.stack([tensor(c, px) for c in crops])[None] for px in (512, 1024)},
                "camera_angle_x": torch.full((1, v), angle, dtype=torch.float32),
                "camera_distance": torch.full((1, v), distance, dtype=torch.float32),
                "transform_matrix": torch.tensor(np.stack([camera_to_world(a, distance) for a in angles[:v]]),
                                                 dtype=torch.float32)[None],
                "mesh_scale": 1.0,
            }
            meshes, (_, _, res) = pipe.run_mv(views, **common)
        else:
            meshes, (_, _, res) = pipe.run(ready, camera_params=camera, preprocess_image=False, **common)
    except torch.cuda.OutOfMemoryError:
        _ol.fail(f"The GPU ran out of memory at {size}. Close other programs that use the GPU, or use TRELLIS.2 at 512.")
    flow_euler.tqdm = orig_tqdm
    mesh, layout = meshes[0], pipe.pbr_attr_layout
    del pipe, naf
    torch.cuda.empty_cache()
    _ol.progress(0.8, "Baking the textures and writing the GLB")
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords, attr_layout=layout, grid_size=res,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=int(p.get("faces", 300_000)),
        texture_size=int(p.get("texture_size", 2048)), remesh=True, remesh_band=1, remesh_project=0, verbose=True)
    glb.apply_transform(np.array([[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64))
    out = od / f"{src.stem}_pixal3d.glb"
    glb.export(str(out), extension_webp=True)
    _ol.metric("seconds", round(time.monotonic() - t0, 1))
    _ol.metric("resolution", size)
    if many:
        _ol.metric("views", len(srcs))
    _ol.artifact("mesh", out, "Textured mesh (GLB)", up="+Y")
    _ol.output("mesh_path", str(out))
    _ol.progress(1.0, "Mesh ready")


if __name__ == "__main__":
    main()
