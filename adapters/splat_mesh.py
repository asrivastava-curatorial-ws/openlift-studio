"""Extract a coloured triangle mesh from a trained Gaussian splat.

Renders expected depth + colour from the training cameras with gsplat, fuses them into a
truncated signed-distance volume (PyTorch, on the GPU) and runs marching cubes
(scikit-image). Only voxel cells observed by the cameras produce triangles.
Environment: gsplat.  Outputs: mesh_path (GLB), mesh_stl, mesh_obj
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

import _ol
import _scene

DETAIL = {"coarse": 256, "medium": 400, "fine": 560}


def fuse_tsdf(frames, lo, hi, res, device, trunc_vox: float = 4.0):
    """frames: list of (K[3,3], w2c[4,4], depth[H,W], rgb[H,W,3] float 0..1) as torch tensors on device."""
    import torch
    size = hi - lo
    voxel = float(size.max() / res)
    dims = [max(8, int(np.ceil(s / voxel))) for s in size]
    trunc = trunc_vox * voxel
    tsdf = torch.ones(dims, device=device)
    weight = torch.zeros(dims, device=device)
    color = torch.zeros(dims + [3], device=device)
    xs = torch.tensor(lo[0], device=device) + (torch.arange(dims[0], device=device) + 0.5) * voxel
    ys = torch.tensor(lo[1], device=device) + (torch.arange(dims[1], device=device) + 0.5) * voxel
    zs = torch.tensor(lo[2], device=device) + (torch.arange(dims[2], device=device) + 0.5) * voxel
    gy, gz = torch.meshgrid(ys, zs, indexing="ij")
    for n, (K, w2c, depth, rgb) in enumerate(frames):
        H, W = depth.shape
        R, t = w2c[:3, :3], w2c[:3, 3]
        for i in range(dims[0]):  # one X-slice at a time keeps memory bounded
            pts = torch.stack([torch.full_like(gy, xs[i]), gy, gz], -1).reshape(-1, 3)
            cam = pts @ R.T + t
            z = cam[:, 2]
            u = (K[0, 0] * cam[:, 0] / z.clamp_min(1e-6) + K[0, 2]).floor().long()
            v = (K[1, 1] * cam[:, 1] / z.clamp_min(1e-6) + K[1, 2]).floor().long()
            ok = (z > 1e-4) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if not ok.any():
                continue
            idx = ok.nonzero()[:, 0]
            d = depth[v[idx], u[idx]]
            has = d > 0
            idx, d = idx[has], d[has]
            sdf = d - z[idx]
            keep = sdf > -trunc
            idx, sdf = idx[keep], sdf[keep]
            val = (sdf / trunc).clamp(max=1.0)
            flat_t = tsdf[i].reshape(-1)
            flat_w = weight[i].reshape(-1)
            flat_c = color[i].reshape(-1, 3)
            w_old = flat_w[idx]
            flat_t[idx] = (flat_t[idx] * w_old + val) / (w_old + 1)
            near = sdf.abs() < trunc
            ci = idx[near]
            cw = w_old[near]
            flat_c[ci] = (flat_c[ci] * cw[:, None] + rgb[v[ci], u[ci]]) / (cw[:, None] + 1)
            flat_w[idx] = w_old + 1
        yield n
    fuse_tsdf.result = (tsdf, weight, color, voxel, lo)


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    out = spec.outputs
    splat = Path(out.get("splat_path") or "")
    if not splat.exists():
        _ol.fail("No trained splat to mesh.")
    reference = os.environ.get("OPENLIFT_REFERENCE_RASTERIZER") == "1"
    import torch
    import trimesh
    from skimage.measure import marching_cubes
    if reference:
        from _ref_raster import rasterization
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            _ol.fail("PyTorch cannot see a CUDA GPU.")
        from gsplat import rasterization
        device = torch.device("cuda")

    if out.get("cameras_json") and Path(out["cameras_json"]).exists():
        views, _ = _scene.load_cameras_json(Path(out["cameras_json"]))
    else:  # LichtFeld output: splat and cameras both in COLMAP coordinates
        views, _, _ = _scene.load_dataset(Path(out["dataset_dir"]))
    g = _ol.read_ply_gaussians(splat)
    means = torch.tensor(g["means"], device=device)
    quats = torch.nn.functional.normalize(torch.tensor(g["quats"], device=device), dim=-1)
    scales = torch.exp(torch.tensor(g["scales"], device=device))
    opac = torch.sigmoid(torch.tensor(g["opacities"], device=device))
    sh = np.concatenate([g["sh0"][:, None, :], g["shN"]], 1)
    colors = torch.tensor(sh, device=device)
    sh_degree = int(round(np.sqrt(sh.shape[1]))) - 1

    solid = g["means"][g["opacities"] > 0]
    if len(solid) < 10:
        solid = g["means"]
    lo, hi = np.percentile(solid, 0.5, axis=0), np.percentile(solid, 99.5, axis=0)
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    res = 48 if reference else DETAIL.get(p.get("mesh_detail", "medium"), 400)
    max_side = 96 if reference else 1000
    step = max(1, len(views) // (10 if reference else 120))
    chosen = views[::step]
    frames = []
    for k, v in enumerate(chosen):
        s = min(1.0, max_side / max(v.width, v.height))
        W, H = max(1, int(v.width * s)), max(1, int(v.height * s))
        K = v.K.copy()
        K[0] *= W / v.width
        K[1] *= H / v.height
        Kt = torch.tensor(K, dtype=torch.float32, device=device)
        w2c = torch.tensor(v.w2c, dtype=torch.float32, device=device)
        with torch.no_grad():
            r, a, _ = rasterization(means=means, quats=quats, scales=scales, opacities=opac, colors=colors,
                                    viewmats=w2c[None], Ks=Kt[None], width=W, height=H, sh_degree=sh_degree,
                                    render_mode="RGB+ED", packed=False)
        depth = r[0, ..., 3].clone()
        depth[a[0, ..., 0] < 0.6] = 0.0
        frames.append((Kt, w2c, depth, r[0, ..., :3].clamp(0, 1)))
        _ol.progress(0.02 + 0.3 * (k + 1) / len(chosen), f"Rendering depth {k + 1}/{len(chosen)}")

    for n in fuse_tsdf(frames, lo, hi, res, device):
        _ol.progress(0.32 + 0.45 * (n + 1) / len(frames), f"Fusing depth {n + 1}/{len(frames)} into a {res}³ volume")
    tsdf, weight, color, voxel, lo = fuse_tsdf.result
    _ol.progress(0.8, "Extracting surface (marching cubes)")
    vol = tsdf.cpu().numpy()
    wt = weight.cpu().numpy()
    if not (vol < 0).any() or not (wt > 0).any():
        _ol.fail("No surface could be extracted: the rendered depth never crossed the volume.")
    verts, faces, _, _ = marching_cubes(vol, level=0.0)
    # drop triangles touching unobserved cells (spurious surfaces at the truncation boundary)
    ijk = np.clip(np.floor(verts).astype(int), 0, np.array(vol.shape) - 2)
    seen = np.ones(len(verts), bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                seen &= wt[ijk[:, 0] + dx, ijk[:, 1] + dy, ijk[:, 2] + dz] > 0
    faces = faces[seen[faces].all(1)]
    col = color.cpu().numpy()
    vc = col[tuple(np.clip(np.round(verts).astype(int), 0, np.array(vol.shape) - 1).T)]
    world = lo + (verts + 0.5) * voxel
    mesh = trimesh.Trimesh(world, faces, vertex_colors=np.concatenate(
        [(vc * 255).astype(np.uint8), np.full((len(vc), 1), 255, np.uint8)], 1), process=True)
    # keep the significant connected parts only
    if len(mesh.faces):
        labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
        counts = np.bincount(labels)
        keep = counts[labels] >= max(30, 0.02 * counts.max())
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
    if len(mesh.faces) == 0:
        _ol.fail("The extracted surface was empty after cleaning.")
    target = int(p.get("mesh_faces", 500_000))
    if len(mesh.faces) > target:
        _ol.progress(0.9, f"Simplifying {len(mesh.faces):,} → {target:,} triangles")
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=target)
        except Exception as e:  # noqa: BLE001
            _ol.warn(f"Simplification skipped: {e}")
    od = spec.out_dir()
    glb, stl, obj = od / "mesh.glb", od / "mesh.stl", od / "mesh.obj"
    _ol.export_glb(mesh, glb)
    mesh.export(stl)
    mesh.export(obj)
    n = int(len(mesh.faces))
    _ol.metric("mesh_triangles", n)
    _ol.artifact("mesh", glb, f"Mesh from splat ({n:,} triangles)", up="+Y")
    _ol.artifact("file", stl, "Mesh (STL)")
    _ol.artifact("file", obj, "Mesh (OBJ)")
    _ol.output("mesh_path", str(glb))
    _ol.progress(1.0, f"Mesh with {n:,} triangles")


if __name__ == "__main__":
    main()
