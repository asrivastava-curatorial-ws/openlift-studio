"""Single image → clean, detailed mesh with Tencent's Hunyuan3D 2.1 shape model, used unmodified.

Environment: hunyuan3d (a thin layer over triposg). Follows Hunyuan3D 2.1's own demo:
Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(...)(image=...). Shape only: no colours.
Outputs: mesh_path (GLB), source_image
"""

from __future__ import annotations

import sys
import time

import numpy as np

import _ol
import _shape3d as sh


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    sys.path.insert(0, str(spec.src / "Hunyuan3D-2.1" / "hy3dshape"))
    import torch
    cuda = torch.cuda.is_available()
    if not cuda and not p.get("allow_cpu"):
        _ol.fail("PyTorch cannot see a CUDA GPU.")
    t0 = time.monotonic()
    src = spec.picture()
    _ol.progress(0.02, "Cutting the object out")
    image = sh.cut_out(spec, src)
    od = spec.out_dir()
    ready = od / "input_prepared.png"
    image.save(ready)
    _ol.artifact("image", ready, "Prepared input")

    _ol.progress(0.08, "Loading Hunyuan3D 2.1")
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(str(spec["models"]["hunyuan3d-shape"]), device="cuda" if cuda else "cpu",
                                                            dtype=torch.float16 if cuda else torch.float32)
    steps = int(p.get("steps", 50))
    bar = _ol.StageProgress(0.15, 0.7, share=1.0)

    def on_step(i, t, out) -> None:
        pos = bar.update((i + 1) / steps)
        if pos is not None:
            _ol.progress(pos, f"Shaping: step {i + 1} of {steps}")
    octree = int(p.get("octree", 384))
    try:
        mesh = pipe(image=image, num_inference_steps=steps, guidance_scale=float(p.get("guidance_scale", 5.0)), octree_resolution=octree,
                    num_chunks=int(p.get("chunks", 8000)), generator=torch.Generator("cpu").manual_seed(int(p.get("seed", 42))),
                    callback=on_step, callback_steps=1, output_type="trimesh")
    except torch.cuda.OutOfMemoryError:
        _ol.fail(f"The GPU ran out of memory at detail {octree}. Choose a lower detail, or close other programs that use the GPU.")
    while isinstance(mesh, (list, tuple)):
        mesh = mesh[0] if mesh else None
    if mesh is None or len(mesh.faces) == 0:
        _ol.fail("No surface came out of this picture. Try another seed or a clearer picture.")
    _ol.progress(0.85, "Cleaning and simplifying the surface")
    raw = len(mesh.faces)
    mesh = sh.simplify(sh.drop_crumbs(mesh), int(p.get("faces", 200_000)))
    v = np.asarray(mesh.vertices)
    mesh.vertices = v - (v.max(0) + v.min(0)) / 2
    glb = od / f"{src.stem}_hunyuan3d.glb"
    _ol.export_glb(mesh, glb)
    _ol.metric("triangles", int(len(mesh.faces)))
    _ol.metric("triangles_before", raw)
    _ol.metric("seconds", round(time.monotonic() - t0, 1))
    _ol.artifact("mesh", glb, f"Hunyuan3D shape ({len(mesh.faces):,} triangles, no colours)", up="+Y")
    _ol.output("mesh_path", str(glb))
    _ol.output("source_image", str(ready))
    _ol.progress(1.0, "Shape ready")


if __name__ == "__main__":
    main()
