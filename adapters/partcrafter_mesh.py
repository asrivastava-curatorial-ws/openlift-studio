"""Single image → a model in separate, complete parts with PartCrafter (MIT), used unmodified.

Environment: partcrafter (a thin layer over triposg). Follows PartCrafter's scripts/inference_partcrafter.py; the
background is removed with BiRefNet instead of the non-commercial RMBG. Params: parts (2–16), seed, steps, detail,
faces (all parts together), explode. Outputs: mesh_path (GLB with named parts), exploded_path, parts_dir
"""

from __future__ import annotations

import sys
import time
import types

import numpy as np

import _ol
import _shape3d as sh

COLOURS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948", "#b07aa1", "#9c755f", "#86bcb6", "#ff9da7", "#8cd17d", "#a0cbe8",
           "#d4a6c8", "#d37295", "#499894", "#b6992d"]


def hex_rgb(c: str) -> tuple[int, int, int, int]:
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16), 255


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    sys.path.insert(0, str(spec.src / "PartCrafter"))
    if "torch_cluster" not in sys.modules:           # only its encoder needs it, which is not used here
        stub = types.ModuleType("torch_cluster")
        stub.fps = None
        sys.modules["torch_cluster"] = stub
    import torch
    import trimesh
    cuda = torch.cuda.is_available()
    if not cuda and not p.get("allow_cpu"):
        _ol.fail("PyTorch cannot see a CUDA GPU.")
    t0 = time.monotonic()
    src = spec.picture()
    _ol.progress(0.02, "Cutting the object out")
    image = sh.on_white(sh.cut_out(spec, src))
    od = spec.out_dir()
    ready = od / "input_prepared.png"
    image.save(ready)
    _ol.artifact("image", ready, "Prepared input")
    _ol.progress(0.08, "Loading PartCrafter")
    from src.pipelines.pipeline_partcrafter import PartCrafterPipeline
    pipe = PartCrafterPipeline.from_pretrained(str(spec["models"]["partcrafter"])).to("cuda" if cuda else "cpu",
                                                                                     torch.float16 if cuda else torch.float32)
    n = max(1, min(16, int(p.get("parts", 6))))
    steps = int(p.get("steps", 50))

    # its callback argument does not work (it reads names that do not exist), so progress comes from its two bars
    pipe.progress_bar = sh.Bars([(0.12, 0.72, f"Shaping {n} parts: step"), (0.72, 0.85, "Building part")])
    detail = int(p.get("detail", 8))
    with torch.no_grad():
        try:
            meshes = pipe(image=[image] * n, attention_kwargs={"num_parts": n}, num_tokens=int(p.get("tokens", 1024)),
                          generator=torch.Generator(device=pipe.device).manual_seed(int(p.get("seed", 42))), num_inference_steps=steps,
                          guidance_scale=float(p.get("guidance_scale", 7.0)), max_num_expanded_coords=int(1e9), dense_octree_depth=min(8, detail),
                          hierarchical_octree_depth=detail + 1).meshes
        except torch.cuda.OutOfMemoryError:
            _ol.fail(f"The GPU ran out of memory with {n} parts. Choose fewer parts, or close other programs that use the GPU.")
    del pipe
    good = [(i, m) for i, m in enumerate(meshes) if m is not None and len(m.faces) > 50]
    if not good:
        _ol.fail("No parts came out of this picture. Try another number of parts or another seed.")
    if len(good) < n:
        _ol.warn(f"{n - len(good)} of the {n} parts came out empty. Try another number of parts or seed.")
    _ol.progress(0.86, "Cleaning the parts")
    budget = int(p.get("faces", 200_000))
    total = sum(len(m.faces) for _, m in good)
    parts = [sh.simplify(sh.drop_crumbs(m, 0.01), max(500, round(budget * len(m.faces) / total)) if budget > 0 else 0) for _, m in good]
    allv = np.concatenate([np.asarray(m.vertices) for m in parts])
    mid = (allv.max(0) + allv.min(0)) / 2
    folder = spec.out_dir("parts")
    centres = []
    for k, m in enumerate(parts):
        m.vertices = np.asarray(m.vertices) - mid
        centres.append((np.asarray(m.vertices).max(0) + np.asarray(m.vertices).min(0)) / 2)
        col = hex_rgb(COLOURS[k % len(COLOURS)])
        m.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            name=f"part {k + 1}", baseColorFactor=col, metallicFactor=0.0, roughnessFactor=0.65))
        m.export(folder / f"part-{k + 1:02d}.stl")

    def scene(spread: float) -> trimesh.Scene:
        s = trimesh.Scene()
        for k, m in enumerate(parts):
            t = np.eye(4)
            t[:3, 3] = centres[k] * spread
            s.add_geometry(m, node_name=f"part_{k + 1:02d}", geom_name=f"part_{k + 1:02d}", transform=t)
        return s
    glb = od / f"{src.stem}_parts.glb"
    scene(0.0).export(str(glb))
    spread = float(p.get("explode", 0.8))
    if spread > 0 and len(parts) > 1:
        ex = od / f"{src.stem}_parts-exploded.glb"
        scene(spread).export(str(ex))
        _ol.artifact("mesh", ex, "Exploded view", up="+Y")
        _ol.output("exploded_path", str(ex))
    _ol.artifact("mesh", glb, f"Model in {len(parts)} parts", up="+Y")
    _ol.artifact("folder", folder, f"Every part as STL ({len(parts)})")
    _ol.metric("parts", len(parts))
    _ol.metric("triangles", int(sum(len(m.faces) for m in parts)))
    _ol.metric("seconds", round(time.monotonic() - t0, 1))
    _ol.output("mesh_path", str(glb))
    _ol.output("parts_dir", str(folder))
    _ol.output("source_image", str(ready))
    _ol.progress(1.0, f"{len(parts)} parts")


if __name__ == "__main__":
    main()
