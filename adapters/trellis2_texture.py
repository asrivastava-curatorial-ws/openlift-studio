"""Paint PBR textures onto an existing mesh with TRELLIS.2's texturing pipeline (MIT), unmodified.

Environment: trellis2. Mirrors TRELLIS.2's example_texturing.py:
Trellis2TexturingPipeline.from_pretrained(..., config_file="texturing_pipeline.json").run(mesh, image)
Inputs: outputs.mesh_path (e.g. from TripoSG) + the source image.
Outputs: mesh_path (textured GLB)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import _ol


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    src = spec.src / "TRELLIS.2"
    sys.path.insert(0, str(src))
    try:
        import flash_attn  # noqa: F401
        os.environ.setdefault("ATTN_BACKEND", "flash_attn")
    except ImportError:
        os.environ.setdefault("ATTN_BACKEND", "xformers")
    import torch
    import trimesh
    from PIL import Image
    if not torch.cuda.is_available():
        _ol.fail("PyTorch cannot see a CUDA GPU.")
    from trellis2.pipelines import Trellis2TexturingPipeline
    from trellis2.pipelines import rembg as rembg_mod

    Base = rembg_mod.BiRefNet

    class OpenMatting(Base):  # type: ignore[misc, valid-type]
        def __init__(self, model_name: str = "", **kw):
            super().__init__(model_name="ZhengPeng7/BiRefNet")

    rembg_mod.BiRefNet = OpenMatting
    mesh_path = Path(spec.outputs.get("mesh_path") or "")
    image_path = Path(spec.outputs.get("source_image") or spec.input_list("image")[0])
    if not mesh_path.exists():
        _ol.fail("No mesh to texture.")
    _ol.progress(0.05, "Loading TRELLIS.2 texturing models")
    pipe = Trellis2TexturingPipeline.from_pretrained(spec["models"]["trellis2-4b"], config_file="texturing_pipeline.json")
    pipe.low_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3 < 30
    pipe.cuda()
    mesh = trimesh.load(str(mesh_path), force="mesh")
    _ol.progress(0.25, "Generating PBR texture")
    res = int(p.get("texture_resolution", 1024))
    out = pipe.run(mesh, Image.open(image_path), seed=int(p.get("seed", 42)), resolution=res,
                   texture_size=int(p.get("texture_size", 2048)))
    od = spec.out_dir()
    glb = od / (mesh_path.stem.replace("_triposg", "") + "_textured.glb")
    out.export(str(glb), extension_webp=True)
    _ol.artifact("mesh", glb, "Textured mesh (PBR GLB)", up="+Y")
    _ol.output("mesh_path", str(glb))
    _ol.progress(1.0, "Texture ready")


if __name__ == "__main__":
    main()
