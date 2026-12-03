"""Dataset loading and scene normalisation shared by the gsplat trainer and the mesher."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import _colmap


@dataclass
class View:
    name: str
    path: Path
    K: np.ndarray        # 3x3 (pixels, at the stored image size)
    w2c: np.ndarray      # 4x4 world -> camera (OpenCV: x right, y down, z forward)
    width: int
    height: int


def load_dataset(dataset_dir: Path) -> tuple[list[View], np.ndarray, np.ndarray]:
    """Return views (sorted by name), points xyz [N,3] and colours [N,3] uint8."""
    d = Path(dataset_dir)
    cams, imgs, pts = _colmap.read_model(d / "sparse" / "0")
    views = []
    for im in sorted(imgs.values(), key=lambda i: i.name):
        cam = cams[im.camera_id]
        if cam.model not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise ValueError(f"camera model {cam.model} is not undistorted (expected PINHOLE)")
        views.append(View(im.name, d / "images" / im.name, cam.K(), im.world_to_cam(), cam.width, cam.height))
    return views, pts.xyz.astype(np.float64), pts.rgb


def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        # 180°: rotate about any axis orthogonal to a
        axis = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (np.linalg.norm(v) ** 2))


def normalizing_transform(views: list[View], points: np.ndarray) -> np.ndarray:
    """Similarity transform (4x4) that makes the scene Y-up, centred and roughly unit-sized.

    * up    = average camera up direction (OpenCV cameras look along +z, y points down)
    * centre = point closest to all viewing rays when the cameras look inward (object
               scans), otherwise the median of the sparse points (rooms, façades)
    * scale = 1 / median camera distance to that centre
    """
    c2w = np.stack([np.linalg.inv(v.w2c) for v in views])
    centers = c2w[:, :3, 3]
    ups = -c2w[:, :3, 1]
    up = ups.mean(0)
    if np.linalg.norm(up) < 1e-6:
        up = np.array([0.0, -1.0, 0.0])
    R = _rot_between(up, np.array([0.0, 1.0, 0.0]))
    # least-squares point nearest to all camera optical axes
    fwd = c2w[:, :3, 2]
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, dvec in zip(centers, fwd):
        dvec = dvec / np.linalg.norm(dvec)
        P = np.eye(3) - np.outer(dvec, dvec)
        A += P
        b += P @ o
    focus = None
    try:
        cand = np.linalg.solve(A, b)
        dist = np.linalg.norm(centers - cand, axis=1)
        # inward-looking if the focus lies in front of most cameras and not absurdly far
        in_front = np.mean(np.einsum("ij,ij->i", cand - centers, fwd) > 0)
        spread = np.median(np.linalg.norm(centers - centers.mean(0), axis=1)) + 1e-9
        if in_front > 0.8 and np.median(dist) < 6 * spread + 1e-9:
            focus = cand
    except np.linalg.LinAlgError:
        pass
    if focus is None:
        focus = np.median(points, axis=0) if len(points) else centers.mean(0)
    scale = 1.0 / max(np.median(np.linalg.norm(centers - focus, axis=1)), 1e-6)
    T = np.eye(4)
    T[:3, :3] = scale * R
    T[:3, 3] = -scale * (R @ focus)
    return T


def apply_transform(views: list[View], points: np.ndarray, T: np.ndarray) -> tuple[list[View], np.ndarray]:
    s = np.cbrt(np.linalg.det(T[:3, :3]))
    R = T[:3, :3] / s
    out = []
    for v in views:
        c2w = np.linalg.inv(v.w2c)
        new = np.eye(4)
        new[:3, :3] = R @ c2w[:3, :3]
        new[:3, 3] = T[:3, :3] @ c2w[:3, 3] + T[:3, 3]
        out.append(View(v.name, v.path, v.K, np.linalg.inv(new), v.width, v.height))
    pts = points @ T[:3, :3].T + T[:3, 3] if len(points) else points
    return out, pts


def scene_extent(views: list[View]) -> float:
    centers = np.stack([np.linalg.inv(v.w2c)[:3, 3] for v in views])
    return float(np.max(np.linalg.norm(centers - centers.mean(0), axis=1)))


def save_cameras_json(path: Path, views: list[View], T: np.ndarray | None = None) -> None:
    data = {"convention": "OpenCV camera (x right, y down, z forward); world Y-up after normalisation",
            "world_from_colmap": (T.tolist() if T is not None else np.eye(4).tolist()),
            "cameras": [{"name": v.name, "path": str(v.path), "width": v.width, "height": v.height,
                         "K": v.K.tolist(), "c2w": np.linalg.inv(v.w2c).tolist()} for v in views]}
    Path(path).write_text(json.dumps(data, indent=1))


def load_cameras_json(path: Path) -> tuple[list[View], np.ndarray]:
    data = json.loads(Path(path).read_text())
    views = [View(c["name"], Path(c["path"]), np.array(c["K"]), np.linalg.inv(np.array(c["c2w"])), c["width"], c["height"])
             for c in data["cameras"]]
    return views, np.array(data["world_from_colmap"])
