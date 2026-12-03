"""Mesh → candidate CadQuery programs with cadrille (ICLR 2026), point-cloud mode.

Environment: cadrille. Uses the upstream ``cadrille.Cadrille`` model class and ``collate`` function
unmodified. Pre-processing follows the authors' CAD-Recode demo: centre the mesh on its bounding box,
scale the longest side to 2, sample 8192 surface points, keep 256 by farthest-point sampling.
Outputs: candidates_dir, normalization_json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import _ol

N_POINTS = 256


def farthest_point_sampling(points: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(points)
    idx = np.empty(k, dtype=np.int64)
    idx[0] = rng.integers(n)
    dist = np.full(n, np.inf)
    for i in range(1, k):
        dist = np.minimum(dist, np.sum((points - points[idx[i - 1]]) ** 2, axis=1))
        idx[i] = int(np.argmax(dist))
    return idx


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    src = None
    for cand in spec.input_list("source"):
        if cand.suffix.lower() in (".glb", ".gltf", ".obj", ".stl", ".ply", ".off"):
            src = cand
    if src is None and spec.outputs.get("mesh_path"):
        src = Path(spec.outputs["mesh_path"])
    if src is None or not src.exists():
        _ol.fail("No mesh to convert (give a mesh, or an image so TRELLIS.2 can make one).")
    import torch
    import trimesh
    if not torch.cuda.is_available():
        _ol.fail("PyTorch cannot see a CUDA GPU.")
    sys.path.insert(0, str(spec.src / "cadrille"))
    from cadrille import Cadrille, collate
    from transformers import AutoProcessor

    mesh = trimesh.load(str(src), force="mesh")
    if src.suffix.lower() in (".glb", ".gltf"):  # Y-up → Z-up (CAD convention)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    lo, hi = mesh.bounds
    center = (lo + hi) / 2.0
    extent = float((hi - lo).max())
    if extent <= 0:
        _ol.fail("Degenerate mesh.")
    mesh.apply_translation(-center)
    mesh.apply_scale(2.0 / extent)
    seed = int(p.get("seed", 42))
    np.random.seed(seed)
    dense, _ = trimesh.sample.sample_surface(mesh, 8192, seed=seed)
    dense = np.asarray(dense, dtype=np.float32)
    pc = dense[farthest_point_sampling(dense, N_POINTS, seed)]
    work = spec.step_dir
    np.savez(work / "points.npz", dense=dense, pc=pc)
    norm = {"center": center.tolist(), "extent": extent, "code_units_per_input_unit": 200.0 / extent,
            "source": str(src), "zup_from_gltf": src.suffix.lower() in (".glb", ".gltf")}
    (work / "normalization.json").write_text(json.dumps(norm, indent=1))

    _ol.progress(0.1, "Loading cadrille")
    model_dir = spec["models"]["cadrille-rl"]
    proc_dir = spec["models"]["qwen2-vl-processor"]
    model = Cadrille.from_pretrained(model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    processor = AutoProcessor.from_pretrained(proc_dir, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28,
                                              padding_side="left")
    batch = collate([{"point_cloud": pc, "description": "Generate cadquery code", "file_name": "part"}],
                    processor, n_points=N_POINTS, eval=True)
    k = int(p.get("candidates", 4))
    temp = float(p.get("temperature", 0.6))
    out = work / "candidates"
    out.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    for i in range(k):
        gen_kwargs = dict(max_new_tokens=768)
        if i == 0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs.update(do_sample=True, temperature=temp, top_p=0.95)
        with torch.no_grad():
            ids = model.generate(input_ids=batch["input_ids"].to("cuda"), attention_mask=batch["attention_mask"].to("cuda"),
                                 point_clouds=batch["point_clouds"].to("cuda"), is_pc=batch["is_pc"].to("cuda"),
                                 is_img=batch["is_img"].to("cuda"), pixel_values_videos=None, video_grid_thw=None,
                                 **gen_kwargs)
        text = processor.batch_decode(ids[:, batch["input_ids"].shape[1]:], skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)[0]
        (out / f"cand_{i:02d}.py").write_text(text)
        _ol.progress(0.2 + 0.78 * (i + 1) / k, f"Generated candidate {i + 1}/{k}")
    _ol.output("candidates_dir", str(out))
    _ol.output("normalization_json", str(work / "normalization.json"))
    _ol.output("points_npz", str(work / "points.npz"))
    _ol.progress(1.0, f"{k} CadQuery candidates written")


if __name__ == "__main__":
    main()
