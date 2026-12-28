"""A 360° picture → a 3D place you can look around in from a headset; an ordinary photo → a scene with real depth.

MoGe-2 (MIT, Microsoft) estimates how far away everything is. Every pixel then becomes a small flat splat on its surface,
and a second layer continues the background behind the edges of near things (LaMa, Apache-2.0), so that moving the head a
little shows no holes. One picture holds no more than that: the scene is made for standing at the point the picture was
taken from and moving by about half a metre, not for walking through.

Environment: diffusion. Inputs: image, or the picture an earlier step made.
Params: view (auto | 360 | flat), scene_detail (width of the grid), eye_height (m, 0 = the model's own scale), fill_behind,
scene_mesh, compress. Outputs: splat_path, spz_path, mesh_path
"""

from __future__ import annotations

import sys
import time

import numpy as np

import _diffusion as d
import _ol

SKY = 60.0                      # metres: how far away the sky is put at least


# ----------------------------------------------------------------------------- how far away everything is
def moge(spec):
    torch, device, _ = d.torch_setup()
    for name in ("MoGe", "utils3d-moge"):
        sys.path.insert(0, str(spec.src / name))
    from moge.model.v2 import MoGeModel
    folder = d.need(spec, "moge2", "MoGe-2 (depth)")
    net = MoGeModel.from_pretrained(str(d.one_file(folder, "*.pt"))).to(device).eval()

    def look(rgb: np.ndarray, fov: float | None = None) -> dict:
        x = torch.from_numpy(rgb.copy()).to(device).permute(2, 0, 1).float() / 255.0
        with torch.inference_mode():
            out = net.infer(x, fov_x=fov, apply_mask=False, use_fp16=device != "cpu")
        return {k: v.float().cpu().numpy() if v.is_floating_point() else v.cpu().numpy() for k, v in out.items() if hasattr(v, "cpu")}
    return look


def sphere_directions(h: int, w: int) -> np.ndarray:
    """Unit vectors of an equirectangular picture: Y up, the middle of the picture towards −Z, its right side towards +X."""
    lon = ((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi
    lat = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    cl = np.cos(lat)[:, None]
    return np.stack([np.sin(lon)[None] * cl, np.broadcast_to(np.sin(lat)[:, None], (h, w)), -np.cos(lon)[None] * cl], -1).astype(np.float32)


def panorama_distance(rgb: np.ndarray, look, width: int = 1024, view: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Distance (metres, the model's own scale) and where it is known, for a 360° picture: 12 views, joined seamlessly."""
    from moge.utils.panorama import get_panorama_cameras, merge_panorama_depth, split_panorama_image
    ext, intr = get_panorama_cameras()
    views = split_panorama_image(rgb, ext, intr, view)
    dist, known = [], []
    for i, v in enumerate(views):
        out = look(v, 90.0)
        r = np.linalg.norm(out["points"], axis=-1)
        ok = (out["mask"] > 0) & np.isfinite(r) & (r > 0)
        far = np.percentile(r[ok], 99) if ok.any() else 10.0
        dist.append(np.where(ok, r, far).astype(np.float32).clip(1e-3))
        known.append(ok)
        _ol.progress(0.1 + 0.3 * (i + 1) / len(views), f"Measuring distances: view {i + 1} of {len(views)}")
    _ol.progress(0.42, "Joining the views")
    merged, mask = merge_panorama_depth(width, width // 2, dist, known, ext, intr)
    # joining loses the scale: take it back from the views
    scale = float(np.median([np.median(x[k]) for x, k in zip(dist, known) if k.any()] or [1.0])) / float(np.median(merged[mask])) if mask.any() else 1.0
    return merged * scale, mask


# ----------------------------------------------------------------------------- edges and what is behind them
def padded(a: np.ndarray, n: int, wrap: bool) -> np.ndarray:
    pad = [(0, 0), (n, n)] + [(0, 0)] * (a.ndim - 2)
    a = np.pad(a, pad, mode="wrap" if wrap else "edge")
    return np.pad(a, [(n, n)] + [(0, 0)] * (a.ndim - 1), mode="edge")


def crisp(dist: np.ndarray, wrap: bool, rounds: int = 2, jump: float = 0.10) -> np.ndarray:
    """Edges between near and far without the in-between values that would hang in the air. In the end the pixel right next
    to a near thing goes with it: its colour is already half that of the thing, and would show as a line on the wall."""
    import cv2
    k = np.ones((3, 3), np.uint8)
    for r in range(rounds + 1):
        x = padded(np.log(dist), 1, wrap)
        lo, hi = cv2.erode(x, k), cv2.dilate(x, k)
        y = np.where(hi - lo > jump, lo if r == rounds else np.where(x - lo < hi - x, lo, hi), x)
        dist = np.exp(y[1:-1, 1:-1])
    return dist.astype(np.float32)


def jumps(dist: np.ndarray, wrap: bool, least: float = 0.07) -> np.ndarray:
    """Pixels on the far side of a sudden step in distance. A floor or wall running away from the viewer is no step: there
    the difference between neighbours changes slowly."""
    x = np.log(dist)
    far = np.zeros(dist.shape, bool)
    for axis in (0, 1):
        y = np.moveaxis(x, axis, 0)
        n = 3
        # at the picture's border a slope goes on as it was: a floor that ends there is no edge
        y = np.pad(y, [(n, n), (0, 0)], mode="wrap") if wrap and axis == 1 else np.pad(y, [(n, n), (0, 0)], mode="reflect", reflect_type="odd")
        g = np.diff(y, axis=0)                               # g[i] = step from i to i + 1
        a = np.abs(g)
        around = np.maximum(np.maximum(a[:-4], a[1:-3]), np.maximum(a[3:-1], a[4:]))      # the steps one and two pixels away
        mid = g[2:-2]
        big = np.abs(mid) > least + 1.5 * np.minimum(around, np.minimum(np.maximum(a[:-4], a[1:-3]), np.maximum(a[3:-1], a[4:])) * 3)
        up, down = big & (mid > 0), big & (mid < 0)
        # y index of mid[i] is the step from (i + 2) to (i + 3) in padded coordinates = (i − 1) to i in picture coordinates
        out = np.zeros(np.moveaxis(far, axis, 0).shape, bool)
        size = out.shape[0]
        out |= up[:size]                                     # the farther one is pixel i
        out |= down[1:size + 1]                              # the farther one is pixel i, the step goes to i + 1
        far |= np.moveaxis(out, 0, axis)
    return far


def behind(dist: np.ndarray, pixel: float, lean: float, wrap: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The strip behind the edges of near things that comes into view when the head moves by ``lean`` metres; ``pixel`` = the
    angle of one pixel (rad). → (the strip, a strip twice as wide to continue the background into, distance there)"""
    import cv2
    from scipy.ndimage import distance_transform_edt
    far = jumps(dist, wrap)
    most = round((0.12 if wrap else 0.25) * dist.shape[1])
    n = 2 * most + 2 if wrap else 0
    f = np.pad(far, [(0, 0), (n, n)], mode="wrap") if n else far
    if not f.any():
        z = np.zeros(dist.shape, bool)
        return z, z, dist
    away, (iy, ix) = distance_transform_edt(~f, return_indices=True)
    big = np.pad(dist, [(0, 0), (n, n)], mode="wrap") if n else dist
    back = big[iy, ix]
    near = big < 0.94 * back
    reach = np.clip(lean * (1 / big - 1 / back) / pixel, 5, most)
    wide = near & (away <= 2 * reach)
    # the background's distance spreads smoothly instead of in rays from single edge pixels
    w, k = wide.astype(np.float32), (2 * max(2, round(0.008 * dist.shape[1])) + 1,) * 2
    soft = np.exp(cv2.blur((np.log(back) * w).astype(np.float32), k) / np.maximum(cv2.blur(w, k), 1e-6))
    back = np.where(wide, np.maximum(soft, big * 1.02), big).astype(np.float32)
    cut = (slice(None), slice(n, n + dist.shape[1])) if n else (slice(None), slice(None))
    return (wide & (away <= reach))[cut], wide[cut], back[cut]


# ----------------------------------------------------------------------------- splats
def tangents(pos: np.ndarray, dirs: np.ndarray, dist: np.ndarray, wrap: bool, limit: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """How the surface runs from pixel to pixel (along x and along y). Across an edge, and wherever a surface is seen at a very
    flat angle, the pixel faces the viewer instead."""
    out = []
    for axis in (1, 0):
        ps, ds = [], []
        for sign in (1, -1):
            if axis == 1 and wrap:
                p, dd = np.roll(pos, -sign, 1), np.roll(dirs, -sign, 1)
            else:
                idx = np.clip(np.arange(pos.shape[axis]) + sign, 0, pos.shape[axis] - 1)
                p, dd = np.take(pos, idx, axis), np.take(dirs, idx, axis)
            ps.append((p - pos) * sign)
            ds.append((dd - dirs) * sign)
        a, b = ps
        la, lb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        # on a picture border one of the two is zero; at an edge take the side that stays on the surface
        t = np.where(((la <= lb) & (la > 0) | (lb == 0))[..., None], a, b)
        flat = np.where((np.linalg.norm(ds[0], axis=-1) > 0)[..., None], ds[0], ds[1]) * dist[..., None]
        lt, lf = np.linalg.norm(t, axis=-1), np.linalg.norm(flat, axis=-1)
        t = np.where((lt > limit * lf)[..., None], flat, t)
        out.append(t.astype(np.float32))
    return out[0], out[1]


def disks(tu: np.ndarray, tv: np.ndarray, sigma: float = 0.66, thin: float = 0.12) -> tuple[np.ndarray, np.ndarray]:
    """log scales [N,3] and quaternions [N,4] (wxyz) of flat splats that cover the parallelogram of each pixel."""
    # principal axes of tu·tuᵀ + tv·tvᵀ inside their plane (closed form, no eigen solver)
    n = np.cross(tu, tv)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = ln[:, 0] > 1e-12
    lu = np.linalg.norm(tu, axis=-1, keepdims=True).clip(1e-9)
    e1 = tu / lu
    n = np.where(ok[:, None], n / ln.clip(1e-12), np.cross(e1, np.where(np.abs(e1[:, 1:2]) < 0.9, [[0, 1, 0]], [[1, 0, 0]])))
    n /= np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-9)
    e2 = np.cross(n, e1)
    ux, vx, vy = lu[:, 0], (tv * e1).sum(-1), (tv * e2).sum(-1)
    a, b, c = ux * ux + vx * vx, vx * vy, vy * vy
    half, diff = (a + c) / 2, np.sqrt(((a - c) / 2) ** 2 + b * b)
    l1, l2 = np.sqrt(half + diff), np.sqrt(np.maximum(half - diff, 1e-12))
    ang = 0.5 * np.arctan2(2 * b, a - c)
    x = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
    y = np.cross(n, x)
    l2 = np.maximum(l2, l1 * 0.05)
    scales = np.log(np.stack([l1 * sigma, l2 * sigma, l2 * sigma * thin], -1).clip(1e-7))
    return scales.astype(np.float32), quaternions(x, y, n)


def quaternions(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Rotation matrices with these columns → wxyz."""
    m00, m10, m20, m01, m11, m21, m02, m12, m22 = x[:, 0], x[:, 1], x[:, 2], y[:, 0], y[:, 1], y[:, 2], z[:, 0], z[:, 1], z[:, 2]
    q = np.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], -1).clip(0)
    k = q.argmax(-1)
    s = np.sqrt(q[np.arange(len(q)), k])                    # = 2·(the largest part)
    rows = [np.stack([s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s], -1), np.stack([(m21 - m12) / s, s, (m01 + m10) / s, (m02 + m20) / s], -1),
            np.stack([(m02 - m20) / s, (m01 + m10) / s, s, (m12 + m21) / s], -1), np.stack([(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, s], -1)]
    out = np.select([(k == i)[:, None] for i in range(4)], rows) / 2
    return (out / np.linalg.norm(out, axis=-1, keepdims=True)).astype(np.float32)


def even_rows(h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evenly spaced directions instead of the crowding at the poles: row, nearest column, how many pixels each one stands for,
    and the exact direction."""
    rows, cols, wide, dirs = [], [], [], []
    for j in range(h):
        lat = (0.5 - (j + 0.5) / h) * np.pi
        n = max(3, round(w * np.cos(lat)))
        x = (np.arange(n) + 0.5) / n
        lon = (x - 0.5) * 2 * np.pi
        rows.append(np.full(n, j))
        cols.append((x * w).astype(np.int64))
        wide.append(np.full(n, w / n, np.float32))
        dirs.append(np.stack([np.sin(lon) * np.cos(lat), np.full(n, np.sin(lat)), -np.cos(lon) * np.cos(lat)], -1).astype(np.float32))
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(wide), np.concatenate(dirs)


def splats(rgb, dist, dirs, wrap: bool, only: np.ndarray | None = None):
    import cv2
    h, w = dist.shape
    pos = dirs * dist[..., None]
    tu, tv = tangents(pos, dirs, dist, wrap)
    if wrap:
        j, i, wide, exact = even_rows(h, w)
        soft = rgb.astype(np.float32)
        # near the poles one splat stands for many pixels: give it their mean colour
        for row in range(h):
            n = max(3, round(w * np.cos((0.5 - (row + 0.5) / h) * np.pi)))
            if n < 0.75 * w:
                soft[row] = cv2.blur(np.tile(soft[row][None], (1, 3, 1)), (max(1, round(w / n)), 1))[0, w:2 * w]
        rgb = soft
    else:
        j, i = (a.ravel() for a in np.mgrid[0:h, 0:w])
        wide, exact = np.ones(len(j), np.float32), dirs.reshape(-1, 3)
    if only is not None:
        keep = only[j, i]
        j, i, wide, exact = j[keep], i[keep], wide[keep], exact[keep]
    s, q = disks(tu[j, i] * wide[:, None], tv[j, i])
    colour = rgb[j, i].astype(np.float32)
    if wrap:                                                 # between two pixels: a mix of both, unless there is an edge
        x = (np.arctan2(exact[:, 0], -exact[:, 2]) / (2 * np.pi) + 0.5) * w - 0.5
        a, f = np.floor(x).astype(np.int64), (x - np.floor(x)).astype(np.float32)[:, None]
        l, r = a % w, (a + 1) % w
        same = (np.abs(np.log(dist[j, l] / dist[j, r])) < 0.05)[:, None]
        colour = np.where(same, rgb[j, l] * (1 - f) + rgb[j, r] * f, colour)
    sh0 = (colour / 255.0 - 0.5) / 0.28209479177387814
    return exact * dist[j, i][:, None], s, q, np.full(len(j), 4.6, np.float32), sh0          # opacity 0.99


# ----------------------------------------------------------------------------- the light mesh for headsets
def grid_mesh(dist, dirs, wrap: bool, edge: np.ndarray, keep: np.ndarray | None = None) -> dict:
    """The picture bent to its depth as a grid. → {"plain": …, "near": …, "far": …}, each (vertices, triangles, texture coordinates).
    Where something near ends, a cell exists twice: once at the near thing's distance (its texture is cut along the exact
    outline) and once at the background's, so there is neither a crack nor a rubber sheet between the two."""
    h, w = dist.shape
    cols = np.arange(w + 1) % w if wrap else np.arange(w)
    way, r = dirs[:, cols].copy(), dist[:, cols].copy()
    if wrap:                                                 # the seam lies exactly on the picture's border
        seam = way[:, 0] + way[:, w - 1]
        way[:, 0] = way[:, w] = seam / np.linalg.norm(seam, axis=-1, keepdims=True)
        r[:, 0] = r[:, w] = np.sqrt(r[:, 0] * r[:, w - 1])
    H, W = r.shape
    u = np.arange(W) / (W - 1) if wrap else (np.arange(W) + 0.5) / W
    uv = np.stack(np.broadcast_arrays(u[None], 1 - (np.arange(H)[:, None] + 0.5) / H), -1).reshape(-1, 2)
    way, r = way.reshape(-1, 3), r.ravel()
    idx = np.arange(H * W).reshape(H, W)
    a, b, c, e = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    f = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, e], 1)])
    if keep is not None:
        f = f[keep[:, cols].ravel()[f].all(1)]
    z = r[f]
    cut = edge[:, cols].ravel()[f].any(1) & (z.max(1) > 1.07 * z.min(1))
    used, inv = np.unique(f[~cut], return_inverse=True)
    out = {"plain": (way[used] * r[used, None], inv.reshape(-1, 3), uv[used])}
    f, z = f[cut], z[cut]
    middle = np.sqrt(z.min(1) * z.max(1))[:, None]
    for name, there in (("near", np.where(z < middle, z, z.min(1, keepdims=True))), ("far", np.where(z > middle, z, z.max(1, keepdims=True)))):
        out[name] = ((way[f] * there[..., None]).reshape(-1, 3), np.arange(3 * len(f)).reshape(-1, 3), uv[f].reshape(-1, 2))
    return out


def near_side(dist: np.ndarray, reach: int, wrap: bool) -> np.ndarray:
    """Pixels that belong to the nearer one of what is within ``reach`` pixels."""
    import cv2
    x = padded(np.log(dist), reach, wrap)
    k = np.ones((2 * reach + 1,) * 2, np.uint8)
    lo, hi = cv2.erode(x, k), cv2.dilate(x, k)
    return ((x <= (lo + hi) / 2))[reach:-reach, reach:-reach]


def jpeg(rgb: np.ndarray):
    import io
    from PIL import Image
    f = io.BytesIO()
    Image.fromarray(rgb).save(f, "JPEG", quality=92, subsampling=0)
    f.seek(0)
    return Image.open(f)                                     # keeps its format, so it goes into the file as it is


def write_mesh(path, layers) -> int:
    """layers: (name, picture, its cut-out or None, [(vertices, triangles, texture coordinates), …])"""
    import trimesh
    from PIL import Image
    scene, n = trimesh.Scene(), 0
    for name, picture, inside, parts in layers:
        parts = [x for x in parts if len(x[1])]
        if not parts:
            continue
        off = np.cumsum([0] + [len(x[0]) for x in parts])
        v, uv = np.concatenate([x[0] for x in parts]), np.concatenate([x[2] for x in parts])
        f = np.concatenate([x[1] + o for x, o in zip(parts, off)])
        # the picture as its own light: looks the same in every engine, without any lamps
        extra = {}
        if inside is not None:
            hole = np.zeros((*inside.shape, 4), np.uint8)
            hole[..., 3] = inside * np.uint8(255)
            extra = {"baseColorTexture": Image.fromarray(hole, "RGBA"), "alphaMode": "MASK", "alphaCutoff": 0.5}
        mat = trimesh.visual.material.PBRMaterial(name=name, baseColorFactor=(0, 0, 0, 255), metallicFactor=0.0, roughnessFactor=1.0,
                                                  emissiveTexture=picture, emissiveFactor=(1.0, 1.0, 1.0), doubleSided=True, **extra)
        m = trimesh.Trimesh(v, f, process=False, visual=trimesh.visual.TextureVisuals(uv=uv, material=mat))
        scene.add_geometry(m, node_name=name, geom_name=name)
        n += len(f)
    scene.export(str(path))
    return n


# ----------------------------------------------------------------------------- the whole thing
def build(rgb, dist, known, wrap: bool, pixel: float, lean: float, fill):
    """dist and known have the size of rgb. ``fill(rgb, mask)`` continues a picture. → (dist, back layer or None)"""
    if known.any() and not known.all():
        dist = np.where(known, dist, max(SKY, 1.5 * float(np.percentile(dist[known], 99))))
    dist = crisp(dist.astype(np.float32), wrap)
    if fill is None:
        return dist, None
    near, wide, back = behind(dist, pixel, lean, wrap)
    if near.sum() < 50:
        return dist, None
    import cv2
    mask = cv2.dilate(wide.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return dist, (fill(rgb, mask), back, near)


def main() -> None:
    import cv2
    from PIL import Image
    spec = _ol.load_spec()
    p = spec.params
    t0 = time.monotonic()
    src = spec.picture()
    image = d.load_image(src).convert("RGB")
    ratio = image.width / image.height
    view = str(p.get("view") or "auto")
    wrap = view == "360" or (view == "auto" and abs(ratio - 2) < 0.04)
    if view == "360" and abs(ratio - 2) > 0.04:
        _ol.fail(f"A full 360° picture is twice as wide as high; this one is {image.width} × {image.height}.")
    width = int(p.get("scene_detail") or 1536)
    if wrap:
        w, h = width, width // 2
    else:
        s = min(1.0, width / max(image.size))
        w, h = max(64, round(image.width * s)), max(64, round(image.height * s))
    if image.width < 0.6 * w:
        _ol.warn(f"The picture is only {image.width} pixels wide, so the scene will look soft.")
    rgb = np.asarray(image.resize((w, h), Image.LANCZOS))
    _ol.progress(0.04, "Loading MoGe-2")
    look = moge(spec)
    if wrap:
        big = np.asarray(image.resize((min(4096, max(2048, image.width)), min(2048, max(1024, image.height))), Image.LANCZOS))
        dist, known = panorama_distance(big, look, int(p.get("merge_width") or 1024))
        dirs = sphere_directions(h, w)
        dist = cv2.resize(np.pad(dist, [(0, 0), (4, 4)], mode="wrap"), (w + 2 * round(4 * w / dist.shape[1]), h), interpolation=cv2.INTER_LINEAR)
        cut = (dist.shape[1] - w) // 2
        dist = dist[:, cut:cut + w]
        known = cv2.resize(known.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    else:
        out = look(rgb)
        pts, K = out["points"], out["intrinsics"]
        dist = np.linalg.norm(pts, axis=-1)
        known = (out["mask"] > 0) & np.isfinite(dist) & (dist > 0)
        dist = np.where(known, dist, 1.0)
        x = ((np.arange(w) + 0.5) / w - K[0, 2]) / K[0, 0]
        y = ((np.arange(h) + 0.5) / h - K[1, 2]) / K[1, 1]
        dirs = np.stack(np.broadcast_arrays(x[None], -y[:, None], -np.ones((1, 1))), -1).astype(np.float32)
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    del look
    d.forget()
    if known.sum() < 0.02 * known.size:
        _ol.fail("No surfaces were found in this picture (only sky?).")

    eye = float(p.get("eye_height") or 0)
    if wrap and eye > 0:
        down = (dirs[..., 1] < -np.sin(np.deg2rad(50))) & known
        if down.sum() > 100:
            drop = float(np.median(-dirs[..., 1][down] * dist[down]))
            dist = dist * (eye / drop)
            _ol.log(f"The floor was {drop:.2f} m below the camera; scaled to {eye:.2f} m.")

    fill = None
    if p.get("fill_behind", True):
        def fill(picture, mask):
            _ol.progress(0.6, "Continuing the background behind near things")
            from image_fill import lama
            n = picture.shape[1] // 8 if wrap else 0        # across the seam of a 360° picture
            a, m = (np.pad(z, [(0, 0), (n, n)] + [(0, 0)] * (z.ndim - 2), mode="wrap") for z in (picture, mask))
            r = np.asarray(lama(spec, Image.fromarray(a), Image.fromarray(m.astype(np.uint8) * 255), max_side=2560))
            r = np.where(m[..., None], r, a)
            return r[:, n:n + picture.shape[1]]
    _ol.progress(0.55, "Finding edges")
    pixel = 2 * np.pi / w if wrap else 1 / (K[0, 0] * w)
    lean = 0.4 if wrap else min(0.4, 0.3 * float(np.percentile(dist[known], 5)))          # close-ups: a smaller world
    dist, back = build(rgb, dist, known, wrap, pixel, lean, fill)

    _ol.progress(0.78, "Making splats")
    parts = [splats(rgb, dist, dirs, wrap)]
    if back:
        parts.append(splats(back[0], back[1], dirs, wrap, only=back[2]))
    mean, scale, quat, alpha, sh0 = (np.concatenate(x) for x in zip(*parts))
    od = spec.out_dir()
    stem = _ol.file_name(src.stem, "scene")
    stands = eye if wrap and eye > 0 else 1.6            # how high above its floor the scene is looked at
    ply = od / f"{stem}_scene.ply"
    n = _ol.write_ply_gaussians(ply, mean, scale, quat, alpha, sh0)
    what = "360° place" if wrap else "Scene with depth"
    _ol.artifact("splat", ply, f"{what} ({n:,} splats)", count=n, up="+Y", inside=True, eye=stands)
    _ol.output("splat_path", str(ply))
    if p.get("compress", True):
        import _splat
        spz = od / f"{stem}_scene.spz"
        _splat.write_spz(spz, _splat.load(ply))
        _ol.artifact("splat", spz, f"The same, compressed for the web and headsets ({spz.stat().st_size / 1e6:.1f} MB)", count=n, up="+Y",
                     inside=True, eye=stands)
        _ol.output("spz_path", str(spz))
    if p.get("scene_mesh", True):
        _ol.progress(0.9, "Making the light mesh")
        gw = min(w, 448 if wrap else 384)
        gh = max(8, round(gw * h / w))

        def small(a, how=cv2.INTER_NEAREST):
            return cv2.resize(a, (gw, gh), interpolation=how)
        gd = sphere_directions(gh, gw) if wrap else small(dirs, cv2.INTER_LINEAR)
        gd = gd / np.linalg.norm(gd, axis=-1, keepdims=True)
        tex = rgb if not wrap else np.asarray(image.resize((min(4096, max(2048, image.width)), min(2048, max(1024, image.height))), Image.LANCZOS))

        def edges(a):
            e = cv2.resize(jumps(a, wrap).astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0
            return cv2.dilate(e.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        front = grid_mesh(small(dist), gd, wrap, edges(dist))
        picture = jpeg(tex)
        cell = max(1, round(w / gw))
        outline = np.asarray(Image.fromarray(near_side(dist, 2 * cell, wrap)).resize((min(4096, 2 * w), min(4096, 2 * w) * h // w), Image.BICUBIC))
        layers = [("picture", picture, None, [front["plain"]]), ("outlines", picture, outline, [front["near"]])]
        if back:
            rear = grid_mesh(small(back[1]), gd, wrap, edges(back[1]), small(back[2].astype(np.uint8)) > 0)
            layers.append(("behind", jpeg(back[0]), None, [front["far"], rear["plain"], rear["far"]]))
        else:
            layers.append(("behind", picture, None, [front["far"]]))
        glb = od / f"{stem}_scene.glb"
        tris = write_mesh(glb, layers)
        _ol.artifact("mesh", glb, f"Light mesh for headsets and game engines ({tris:,} triangles)", up="+Y", inside=True, eye=stands)
        _ol.output("mesh_path", str(glb))
    _ol.metric("splats", n)
    _ol.metric("seconds", round(time.monotonic() - t0, 1))
    _ol.metric("kind", "360°" if wrap else "flat picture")
    _ol.progress(1.0, "Scene ready")


if __name__ == "__main__":
    main()
