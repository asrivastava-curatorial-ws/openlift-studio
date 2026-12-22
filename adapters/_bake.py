"""Texture baking from a detailed mesh onto a simplified one (colour + tangent-space normal map).

The simplified mesh is UV-unwrapped with xatlas, its atlas is rasterised (one face id per texel, with
barycentric weights), and every texel takes the colour and surface normal of the nearest point on the
detailed mesh (dense surface samples in a k-d tree). Normal maps use the OpenGL / glTF convention
(+X right, +Y up in texture space) with per-vertex tangents in the MikkTSpace style, which is what
three.js, Blender, Godot and Unity expect for glTF files without stored tangents.
"""

from __future__ import annotations

import numpy as np

import _ol


def decimate(mesh, faces: int):
    """Quadric decimation to about ``faces`` triangles (no-op when already below)."""
    if len(mesh.faces) <= faces:
        return mesh.copy()
    try:
        out = mesh.simplify_quadric_decimation(face_count=int(faces))
    except Exception as e:  # noqa: BLE001
        _ol.warn(f"Decimation failed ({e}); using the full mesh.")
        return mesh.copy()
    out.remove_unreferenced_vertices()
    return out


def unwrap(mesh):
    """xatlas atlas for ``mesh``: (vertices, faces, uv, vmap) with vertices split along UV seams."""
    import xatlas
    vmap, idx, uv = xatlas.parametrize(mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32))
    return mesh.vertices[vmap].astype(np.float64), idx.astype(np.int64), uv.astype(np.float64), vmap


def rasterize(uv: np.ndarray, faces: np.ndarray, size: int):
    """Face id per texel (-1 = empty) and barycentric weights, for an atlas of ``size``² texels.

    Row 0 is the top of the image; ``uv`` is in trimesh's convention (v = 0 at the bottom)."""
    from PIL import Image, ImageDraw
    img = Image.new("I", (size, size), -1)
    draw = ImageDraw.Draw(img)
    px = np.empty_like(uv)
    px[:, 0] = uv[:, 0] * size
    px[:, 1] = (1.0 - uv[:, 1]) * size
    tri = px[faces]
    for i, t in enumerate(tri.tolist()):
        draw.polygon([(t[0][0], t[0][1]), (t[1][0], t[1][1]), (t[2][0], t[2][1])], fill=i)
    fid = np.asarray(img, dtype=np.int32)
    ys, xs = np.nonzero(fid >= 0)
    f = fid[ys, xs]
    p = np.stack([(xs + 0.5) / size, 1.0 - (ys + 0.5) / size], 1)
    a, b, c = uv[faces[f, 0]], uv[faces[f, 1]], uv[faces[f, 2]]
    v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1)
    d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-20, 1e-20, den)
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    w = np.stack([1.0 - w1 - w2, w1, w2], 1).clip(0.0, 1.0)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    return ys, xs, f, w


def vertex_tangents(vertices, faces, uv, normals):
    """Per-vertex tangents (xyz) and handedness (w), accumulated from the faces' UV gradients."""
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    t0, t1, t2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    d1, d2 = t1 - t0, t2 - t0
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-20, 1e-20, r)
    sdir = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    tdir = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    tan = np.zeros_like(vertices)
    bit = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(tan, faces[:, k], sdir)
        np.add.at(bit, faces[:, k], tdir)
    t = tan - normals * (normals * tan).sum(1, keepdims=True)
    ln = np.linalg.norm(t, axis=1, keepdims=True)
    fallback = np.cross(normals, np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    t = np.where(ln > 1e-12, t / np.maximum(ln, 1e-12), fallback / np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-12))
    w = np.where((np.cross(normals, t) * bit).sum(1) < 0.0, -1.0, 1.0)
    return t, w


def surface_samples(mesh, n: int, colors_fn):
    """Dense samples of the detailed mesh: points, colours (RGBA uint8) and interpolated normals."""
    import trimesh
    pts, fi = trimesh.sample.sample_surface(mesh, int(n), seed=0)
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[fi], pts)
    vn = mesh.vertex_normals[mesh.faces[fi]]
    nrm = np.einsum("ij,ijk->ik", bary, vn)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    cols = colors_fn(mesh, pts, fi, bary)
    return pts, cols, nrm


def mesh_colors(mesh, pts, fi, bary):
    """Colour of ``mesh`` at sample points: texture, vertex colours or the material colour."""
    import trimesh
    c = np.full((len(pts), 4), 200, np.uint8)
    vis = mesh.visual
    try:
        img = None
        if vis.kind == "texture" and getattr(vis, "uv", None) is not None:
            mat = getattr(vis, "material", None)
            img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        vc = None if img is not None else _ol.mesh_vertex_colors(mesh)
        if img is not None:
            uv = np.einsum("ij,ijk->ik", bary, vis.uv[mesh.faces[fi]])
            c = trimesh.visual.color.uv_to_color(uv, img)
        elif vc is not None:
            c = np.einsum("ij,ijk->ik", bary, vc[mesh.faces[fi]].astype(float)).clip(0, 255).astype(np.uint8)
        else:
            mat = getattr(vis, "material", None)
            base = getattr(mat, "baseColorFactor", None) if mat is not None else None
            if base is None and mat is not None:
                base = getattr(mat, "main_color", None)
            if base is not None:
                c[:] = np.asarray(base, dtype=np.uint8)
        mat = getattr(vis, "material", None)
        factor = getattr(mat, "baseColorFactor", None) if (img is not None or vc is not None) and mat is not None else None
        if factor is not None:
            c = (c.astype(float) * np.asarray(factor, float).reshape(1, 4) / 255.0).clip(0, 255).astype(np.uint8)
    except Exception as e:  # noqa: BLE001
        _ol.log(f"(colour sampling fallback: {e})")
    return c


def _fill(tex: np.ndarray, filled: np.ndarray) -> np.ndarray:
    """Pad charts outwards so mip-maps and bilinear filtering never see empty texels."""
    from scipy import ndimage
    if filled.all() or not filled.any():
        return tex
    _, (iy, ix) = ndimage.distance_transform_edt(~filled, return_indices=True)
    return tex[iy, ix]


def bake(vertices, faces, uv, normals, tree, sample_cols, sample_nrm, size: int, normal_map: bool = True,
         chunk: int = 1_500_000):
    """Bake colour (and a tangent-space normal map) for the unwrapped mesh. Returns PIL images + coverage."""
    from PIL import Image
    ys, xs, f, w = rasterize(uv, faces, size)
    w = w.astype(np.float32)
    filled = np.zeros((size, size), bool)
    filled[ys, xs] = True
    col = np.zeros((size, size, 3), np.uint8)
    nm = None
    if normal_map:
        T, W = vertex_tangents(vertices, faces, uv, normals)
        nm = np.zeros((size, size, 3), np.uint8)
        nm[..., 0], nm[..., 1], nm[..., 2] = 128, 128, 255
    for s in range(0, len(f), chunk):
        sl = slice(s, s + chunk)
        tri, ww = faces[f[sl]], w[sl, :, None]
        P = (ww * vertices[tri]).sum(1)
        N = (ww * normals[tri]).sum(1)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        _, nn = tree.query(P, workers=-1)
        col[ys[sl], xs[sl]] = sample_cols[nn, :3]
        if normal_map:
            t = (ww * T[tri]).sum(1)
            t -= N * (N * t).sum(1, keepdims=True)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
            hand = np.where((w[sl] * W[tri]).sum(1) < 0.0, -1.0, 1.0)
            b = np.cross(N, t) * hand[:, None]
            nh = sample_nrm[nn]
            ts = np.stack([(nh * t).sum(1), (nh * b).sum(1), (nh * N).sum(1)], 1)
            ts[:, 2] = np.maximum(ts[:, 2], 0.05)           # never point into the surface
            ts /= np.maximum(np.linalg.norm(ts, axis=1, keepdims=True), 1e-12)
            nm[ys[sl], xs[sl]] = np.clip(np.rint((ts * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    color_img = Image.fromarray(_fill(col, filled), "RGB")
    normal_img = Image.fromarray(_fill(nm, filled), "RGB") if normal_map else None
    return color_img, normal_img, float(filled.mean())
