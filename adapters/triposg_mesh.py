"""Single image → high-detail mesh with Tripo's open-source TripoSG (MIT), used unmodified.

Environment: triposg. Mirrors scripts/inference_triposg.py (RMBG-1.4 matting, TripoSGPipeline,
pymeshlab decimation via its simplify_mesh) with weights from the shared Hugging Face cache.
Outputs: mesh_path (GLB, untextured), source_image
"""

from __future__ import annotations

import sys
import time

import numpy as np

import _ol


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    root = spec.src / "TripoSG"
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "scripts"))
    import torch
    import trimesh
    if not torch.cuda.is_available():
        _ol.fail("PyTorch cannot see a CUDA GPU.")
    from briarmbg import BriaRMBG
    from image_process import prepare_image
    from inference_triposg import simplify_mesh
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    t0 = time.monotonic()
    _ol.progress(0.02, "Loading TripoSG")
    rmbg = BriaRMBG.from_pretrained(spec["models"]["rmbg14"]).to("cuda").eval()
    pipe = TripoSGPipeline.from_pretrained(spec["models"]["triposg"]).to("cuda", torch.float16)
    image = spec.input_list("image")[0]
    _ol.progress(0.1, "Removing background")
    img = prepare_image(str(image), bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=rmbg)
    del rmbg
    torch.cuda.empty_cache()
    steps = int(p.get("steps", 50))

    def on_step(pipeline, i, t, kwargs):
        _ol.progress(0.12 + 0.7 * (i + 1) / steps, f"Shape sampling {i + 1}/{steps}")
        return {}

    with torch.no_grad():
        out = pipe(image=img, generator=torch.Generator(device=pipe.device).manual_seed(int(p.get("seed", 42))),
                   num_inference_steps=steps, guidance_scale=float(p.get("guidance_scale", 7.0)),
                   callback_on_step_end=on_step).samples[0]
    _ol.progress(0.85, "Extracting and simplifying the surface")
    mesh = trimesh.Trimesh(out[0].astype(np.float32), np.ascontiguousarray(out[1]))
    faces = int(p.get("tsg_faces", p.get("faces", 200_000)))
    if faces > 0:
        mesh = simplify_mesh(mesh, faces)
    od = spec.out_dir()
    glb = od / f"{image.stem}_triposg.glb"
    _ol.export_glb(mesh, glb)
    src_img = od / "input_prepared.png"
    img.save(src_img)
    _ol.metric("triangles", int(len(mesh.faces)))
    _ol.metric("seconds", round(time.monotonic() - t0, 1))
    _ol.artifact("mesh", glb, f"TripoSG mesh ({len(mesh.faces):,} triangles, untextured)", up="+Y")
    _ol.artifact("image", src_img, "Prepared input")
    _ol.output("mesh_path", str(glb))
    _ol.output("source_image", str(image))
    _ol.progress(1.0, "Mesh ready")


if __name__ == "__main__":
    main()
