"""Single image → PBR-textured GLB with Microsoft TRELLIS.2 (MIT), used unmodified.

Environment: trellis2. Follows TRELLIS.2's own example.py: Trellis2ImageTo3DPipeline.from_pretrained,
pipeline.run(...), mesh.simplify(...), o_voxel.postprocess.to_glb(...).
Runtime-only adjustments (no source edits): choice of matting model, attention backend, and a
progress hook around the sampler's tqdm loop.
Outputs: mesh_path (GLB)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import _ol

STAGES = {"512": 3, "1024": 3, "1024_cascade": 4, "1536_cascade": 4}


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    src = spec.src / "TRELLIS.2"
    if not src.exists():
        _ol.fail("TRELLIS.2 source is missing; reinstall the backend.")
    sys.path.insert(0, str(src))
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    try:
        import flash_attn  # noqa: F401
        os.environ.setdefault("ATTN_BACKEND", "flash_attn")
    except ImportError:
        os.environ.setdefault("ATTN_BACKEND", "xformers")
    import torch
    if not torch.cuda.is_available():
        _ol.fail("PyTorch cannot see a CUDA GPU.")
    gpu = torch.cuda.get_device_properties(0)
    vram = gpu.total_memory / 1024**3
    res = str(p.get("resolution", "512"))
    _ol.log(f"GPU {gpu.name} ({vram:.1f} GB), attention backend {os.environ['ATTN_BACKEND']}, resolution {res}")
    if res != "512" and vram < 22:
        _ol.warn(f"{res} usually needs ~24 GB VRAM; this GPU has {vram:.0f} GB. Use 512 if it runs out of memory.")

    from PIL import Image
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    from trellis2.pipelines import rembg as rembg_mod
    import trellis2.pipelines.samplers.flow_euler as flow_euler
    import o_voxel

    # Matting model: TRELLIS.2 defaults to briaai/RMBG-2.0 (gated, CC BY-NC); OpenLift defaults to the
    # open ZhengPeng7/BiRefNet weights with the same architecture and loader.
    choice = p.get("background", "birefnet")
    matting_repo = "briaai/RMBG-2.0" if choice == "rmbg2" else "ZhengPeng7/BiRefNet"
    Base = rembg_mod.BiRefNet

    class ChosenMatting(Base):  # type: ignore[misc, valid-type]
        def __init__(self, model_name: str = "", **kw):
            super().__init__(model_name=matting_repo)

    rembg_mod.BiRefNet = ChosenMatting

    n_stages = STAGES.get(res, 4)
    stage = {"i": 0}
    orig_tqdm = flow_euler.tqdm

    def tracked(iterable, desc="Sampling", disable=False, **kw):
        items = list(iterable)
        stage["i"] += 1
        k0 = min(stage["i"] - 1, n_stages - 1)
        for k, item in enumerate(items):
            frac = 0.15 + 0.6 * (k0 + (k + 1) / max(len(items), 1)) / n_stages
            _ol.progress(frac, f"{desc} ({stage['i']}/{n_stages}) step {k + 1}/{len(items)}")
            yield item

    flow_euler.tqdm = tracked

    _ol.progress(0.02, "Loading TRELLIS.2 models")
    t0 = time.monotonic()
    model_dir = spec["models"].get("trellis2-4b") or "microsoft/TRELLIS.2-4B"
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(model_dir)
    pipeline.low_vram = vram < 30
    pipeline.cuda()
    _ol.log(f"models loaded in {time.monotonic() - t0:.0f}s (low_vram={pipeline.low_vram})")

    image_path = spec.input_list("image")[0]
    image = Image.open(image_path)
    if choice == "none" and image.mode != "RGBA":
        _ol.warn("‘None’ needs a PNG with transparency; this image has none, so the background is removed anyway.")
    _ol.progress(0.12, "Removing background")
    prepared = pipeline.preprocess_image(image)
    od = spec.out_dir()
    cut = od / "input_prepared.png"
    prepared.save(cut)
    _ol.artifact("image", cut, "Prepared input")

    seed = int(p.get("seed", 42))
    mesh = pipeline.run(prepared, seed=seed, preprocess_image=False, pipeline_type=res)[0]
    flow_euler.tqdm = orig_tqdm
    _ol.progress(0.78, "Post-processing mesh")
    mesh.simplify(16777216)  # nvdiffrast limit, as in TRELLIS.2's example
    del pipeline
    torch.cuda.empty_cache()
    _ol.progress(0.82, "Baking PBR textures and exporting GLB")
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
        attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=int(p.get("faces", 300_000)), texture_size=int(p.get("texture_size", 2048)),
        remesh=True, remesh_band=1, remesh_project=0, verbose=True)
    out = od / f"{image_path.stem}_trellis2.glb"
    glb.export(str(out), extension_webp=True)
    _ol.metric("seconds", round(time.monotonic() - t0, 1))
    _ol.artifact("mesh", out, "Textured mesh (GLB)", up="+Y")
    _ol.output("mesh_path", str(out))
    _ol.progress(1.0, "Mesh ready")


if __name__ == "__main__":
    main()
