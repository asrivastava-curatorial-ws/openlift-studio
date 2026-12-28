"""Shaded views of a mesh on the CPU (numpy z-buffer, no display or GPU needed): the sheet of four views that
Text → CAD's vision check looks at, and that users see as a preview.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

VIEWS = {  # name: (direction the camera looks from, up)
    "isometric": ((1.0, -1.15, 0.85), (0, 0, 1)), "top": ((0, 0, 1), (0, 1, 0)),
    "front": ((0, -1, 0), (0, 0, 1)), "right side": ((1, 0, 0), (0, 0, 1)),
    "from below": ((-0.9, 1.0, -0.9), (0, 0, 1)), "back": ((0, 1, 0), (0, 0, 1)),
}


def _basis(eye, up):
    f = np.asarray(eye, float)
    f /= np.linalg.norm(f)
    r = np.cross(np.asarray(up, float), f)
    r /= np.linalg.norm(r)
    return r, np.cross(f, r), f


def render(vertices: np.ndarray, faces: np.ndarray, view: str, size: int = 460, margin: int = 26) -> np.ndarray:
    """RGB uint8 image: light grey shading, dark lines where the surface turns or ends."""
    r, u, f = _basis(*VIEWS[view])
    P = np.stack([vertices @ r, vertices @ u, vertices @ f], 1)
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)
    scale = (size - 2 * margin) / max(1e-9, float((hi - lo).max()))
    xy = (P[:, :2] - (lo + hi) / 2) * scale
    X, Y, Z = size / 2 + xy[:, 0], size / 2 - xy[:, 1], P[:, 2] * scale
    a, b, c = faces.T
    n = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
    ln = np.linalg.norm(n, axis=1)
    keep = (ln > 1e-12)
    n = n / np.maximum(ln, 1e-12)[:, None]
    keep &= (n @ f) > 1e-4
    depth = np.full((size, size), -np.inf)
    normal = np.zeros((size, size, 3))
    x0s, x1s = np.minimum(np.minimum(X[a], X[b]), X[c]), np.maximum(np.maximum(X[a], X[b]), X[c])
    y0s, y1s = np.minimum(np.minimum(Y[a], Y[b]), Y[c]), np.maximum(np.maximum(Y[a], Y[b]), Y[c])
    for i in np.nonzero(keep)[0]:
        x0, x1 = max(0, int(x0s[i])), min(size - 1, int(x1s[i]) + 1)
        y0, y1 = max(0, int(y0s[i])), min(size - 1, int(y1s[i]) + 1)
        if x0 > x1 or y0 > y1:
            continue
        ia, ib, ic = a[i], b[i], c[i]
        d = (Y[ib] - Y[ic]) * (X[ia] - X[ic]) + (X[ic] - X[ib]) * (Y[ia] - Y[ic])
        if abs(d) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((Y[ib] - Y[ic]) * (gx - X[ic]) + (X[ic] - X[ib]) * (gy - Y[ic])) / d
        w1 = ((Y[ic] - Y[ia]) * (gx - X[ic]) + (X[ia] - X[ic]) * (gy - Y[ic])) / d
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        z = w0 * Z[ia] + w1 * Z[ib] + w2 * Z[ic]
        win = depth[y0:y1 + 1, x0:x1 + 1]
        hit = inside & (z > win)
        win[hit] = z[hit]
        normal[y0:y1 + 1, x0:x1 + 1][hit] = n[i]
    solid = np.isfinite(depth)
    light = _basis((0.55 * r + 0.75 * u + 1.0 * f), (0, 0, 1) if abs(f[2]) < 0.99 else (0, 1, 0))[2]
    shade = np.clip(0.42 + 0.58 * np.clip(normal @ light, 0, 1), 0, 1)
    img = np.full((size, size, 3), 255.0)
    img[solid] = (shade[..., None] * np.array([188, 204, 224.0]))[solid]
    edge = np.zeros((size, size), bool)
    dz = np.where(solid, depth, -1e6)
    for ax in (0, 1):
        s0 = (slice(None, -1), slice(None)) if ax == 0 else (slice(None), slice(None, -1))
        s1 = (slice(1, None), slice(None)) if ax == 0 else (slice(None), slice(1, None))
        turn = (normal[s0] * normal[s1]).sum(-1) < 0.86
        jump = np.abs(dz[s0] - dz[s1]) > 5
        e = (turn & solid[s0] & solid[s1]) | jump
        edge[s0] |= e
    img[edge] = (30, 41, 59)
    return img.astype(np.uint8)


def sheet(mesh_path: str | Path, out_png: str | Path, names=("isometric", "top", "front", "right side"),
          size: int = 460, max_faces: int = 60_000) -> bool:
    """A 2 × 2 sheet of labelled views. False when there is nothing sensible to draw."""
    import trimesh
    from PIL import Image, ImageDraw
    mesh = trimesh.load(str(mesh_path), force="mesh")
    if not len(mesh.faces) or len(mesh.faces) > max_faces:
        return False
    v, f = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    canvas = Image.new("RGB", (2 * size, 2 * size), "white")
    d = ImageDraw.Draw(canvas)
    for k, name in enumerate(names[:4]):
        x, y = (k % 2) * size, (k // 2) * size
        canvas.paste(Image.fromarray(render(v, f, name, size)), (x, y))
        d.text((x + 10, y + 8), name.upper(), fill=(71, 85, 105))
    d.line([(size, 0), (size, 2 * size)], fill=(203, 213, 225))
    d.line([(0, size), (2 * size, size)], fill=(203, 213, 225))
    canvas.save(out_png)
    return True
