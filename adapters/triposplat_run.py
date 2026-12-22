"""Single image → 3D Gaussian splat with TripoSplat (MIT), used unmodified via TripoSplatPipeline.

Environment: triposplat. Mirrors the upstream run_example.py; weights come from the shared
Hugging Face cache (downloaded once by the model manager).
Outputs: splat_path
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import _ol

FILES = {
    "ckpt_path": "diffusion_models/triposplat_fp16.safetensors",
    "decoder_path": "vae/triposplat_vae_decoder_fp16.safetensors",
    "dinov3_path": "clip_vision/dino_v3_vit_h.safetensors",
    "flux2_vae_encoder_path": "vae/flux2-vae.safetensors",
    "rmbg_path": "background_removal/birefnet.safetensors",
}


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    src = spec.src / "TripoSplat"
    sys.path.insert(0, str(src))
    weights = Path(spec["models"]["triposplat"])
    paths = {k: str(weights / v) for k, v in FILES.items()}
    missing = [v for v in paths.values() if not Path(v).exists()]
    if missing:
        _ol.fail("TripoSplat weights are incomplete: " + ", ".join(Path(m).name for m in missing) +
                 ". Remove and re-download the model in Engines.")
    import torch
    if not torch.cuda.is_available():
        _ol.fail("PyTorch cannot see a CUDA GPU.")
    from triposplat import TripoSplatPipeline

    _ol.progress(0.03, "Loading TripoSplat")
    t0 = time.monotonic()
    pipe = TripoSplatPipeline(device="cuda", **paths)
    steps = int(p.get("steps", 20))

    def callback(step, total):
        _ol.progress(0.15 + 0.75 * step / max(total, 1), f"Sampling {step}/{total}")

    image = spec.input_list("image")[0]
    _ol.progress(0.12, "Removing background and encoding image")
    gaussian, prepared = pipe.run(str(image), seed=int(p.get("seed", 42)), steps=steps,
                                  guidance_scale=float(p.get("guidance_scale", 3.0)),
                                  num_gaussians=int(p.get("num_gaussians", 131072)), callback=callback)
    od = spec.out_dir()
    ply = od / f"{image.stem}_triposplat.ply"
    spl = od / f"{image.stem}_triposplat.splat"
    prep = od / "input_prepared.webp"
    gaussian.save_ply(str(ply))
    gaussian.save_splat(str(spl))
    prepared.save(prep)
    _ol.metric("seconds", round(time.monotonic() - t0, 1))
    _ol.artifact("image", prep, "Prepared input")
    _ol.artifact("splat", ply, f"Gaussian splat ({int(p.get('num_gaussians', 131072)):,})", up="-Y")  # TripoSplat's default export transform maps its Z-up frame to the 3DGS -Y-up convention
    _ol.artifact("file", spl, "Compact .splat (web viewers)")
    _ol.output("splat_path", str(ply))
    _ol.progress(1.0, "Splat ready")


if __name__ == "__main__":
    main()
