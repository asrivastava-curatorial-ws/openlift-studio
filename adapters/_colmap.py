"""Minimal reader/writer for COLMAP sparse models (classic cameras/images/points3D format).

Pure Python + numpy so every backend environment can use it. The format is the
one consumed by gsplat's examples, LichtFeld Studio and 4DGaussians.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CAMERA_MODELS = {  # id: (name, num_params)
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
    11: ("RAD_TAN_THIN_PRISM_FISHEYE", 16),
}
MODEL_IDS = {name: (i, n) for i, (name, n) in CAMERA_MODELS.items()}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def K(self) -> np.ndarray:
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "FOV"):
            fx = fy = p[0]
            cx, cy = p[1], p[2]
        else:
            fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


@dataclass
class Image:
    id: int
    qvec: np.ndarray          # w, x, y, z  (world -> camera rotation)
    tvec: np.ndarray          # world -> camera translation
    camera_id: int
    name: str
    xys: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    point3D_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))

    def R(self) -> np.ndarray:
        return qvec2rotmat(self.qvec)

    def world_to_cam(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = self.R()
        m[:3, 3] = self.tvec
        return m

    def center(self) -> np.ndarray:
        return -self.R().T @ self.tvec


@dataclass
class Points:
    ids: np.ndarray
    xyz: np.ndarray
    rgb: np.ndarray
    error: np.ndarray
    tracks: list  # list of (image_ids array, point2D_idx array)


def qvec2rotmat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def rotmat2qvec(R) -> np.ndarray:
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = np.asarray(R).flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    q = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if q[0] < 0:
        q *= -1
    return q


def _read(f, fmt: str):
    size = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(size))


def read_cameras_binary(path: Path) -> dict[int, Camera]:
    cams = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            cid, mid, w, h = _read(f, "iiQQ")
            name, nparams = CAMERA_MODELS[mid]
            params = np.array(_read(f, "d" * nparams))
            cams[cid] = Camera(cid, name, int(w), int(h), params)
    return cams


def read_images_binary(path: Path, with_points: bool = True) -> dict[int, Image]:
    imgs = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = _read(f, "idddddddi")
            name = b""
            while True:
                c = f.read(1)
                if c == b"\0" or not c:
                    break
                name += c
            (npts,) = _read(f, "Q")
            raw = f.read(24 * npts)
            if with_points and npts:
                arr = np.frombuffer(raw, dtype=[("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
                xys = np.stack([arr["x"], arr["y"]], 1)
                pids = arr["id"].copy()
            else:
                xys, pids = np.zeros((0, 2)), np.zeros((0,), dtype=np.int64)
            imgs[iid] = Image(iid, np.array([qw, qx, qy, qz]), np.array([tx, ty, tz]), cid,
                              name.decode("utf-8"), xys, pids)
    return imgs


def read_points3D_binary(path: Path) -> Points:
    ids, xyz, rgb, err, tracks = [], [], [], [], []
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            pid, x, y, z, r, g, b, e, tl = _read(f, "QdddBBBdQ")
            tr = np.frombuffer(f.read(8 * tl), dtype="<i4").reshape(-1, 2)
            ids.append(pid)
            xyz.append((x, y, z))
            rgb.append((r, g, b))
            err.append(e)
            tracks.append((tr[:, 0].copy(), tr[:, 1].copy()))
    return Points(np.array(ids, dtype=np.int64), np.array(xyz, dtype=np.float64).reshape(-1, 3),
                  np.array(rgb, dtype=np.uint8).reshape(-1, 3), np.array(err), tracks)


def read_cameras_text(path: Path) -> dict[int, Camera]:
    cams = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        cid, model, w, h = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
        cams[cid] = Camera(cid, model, w, h, np.array([float(x) for x in parts[4:]]))
    return cams


def read_images_text(path: Path) -> dict[int, Image]:
    imgs = {}
    lines = [l for l in Path(path).read_text().splitlines() if not l.startswith("#")]
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        parts = lines[i].split()
        iid = int(parts[0])
        q = np.array([float(x) for x in parts[1:5]])
        t = np.array([float(x) for x in parts[5:8]])
        cid = int(parts[8])
        name = " ".join(parts[9:])
        pts = lines[i + 1].split() if i + 1 < len(lines) else []
        arr = np.array(pts, dtype=np.float64).reshape(-1, 3) if pts else np.zeros((0, 3))
        imgs[iid] = Image(iid, q, t, cid, name, arr[:, :2], arr[:, 2].astype(np.int64))
        i += 2
    return imgs


def read_points3D_text(path: Path) -> Points:
    ids, xyz, rgb, err, tracks = [], [], [], [], []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        ids.append(int(p[0]))
        xyz.append([float(v) for v in p[1:4]])
        rgb.append([int(v) for v in p[4:7]])
        err.append(float(p[7]))
        tr = np.array(p[8:], dtype=np.int64).reshape(-1, 2)
        tracks.append((tr[:, 0], tr[:, 1]))
    return Points(np.array(ids, dtype=np.int64), np.array(xyz).reshape(-1, 3), np.array(rgb, dtype=np.uint8).reshape(-1, 3),
                  np.array(err), tracks)


def read_model(sparse_dir: Path):
    d = Path(sparse_dir)
    if (d / "cameras.bin").exists():
        return read_cameras_binary(d / "cameras.bin"), read_images_binary(d / "images.bin"), read_points3D_binary(d / "points3D.bin")
    return read_cameras_text(d / "cameras.txt"), read_images_text(d / "images.txt"), read_points3D_text(d / "points3D.txt")


def write_model_text(sparse_dir: Path, cameras: dict[int, Camera], images: dict[int, Image], points: Points,
                     sort_by_name: bool = True) -> None:
    """Write cameras.txt / images.txt / points3D.txt. With ``sort_by_name`` images are written in
    file-name order (4DGaussians derives frame time from that order)."""
    d = Path(sparse_dir)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "cameras.txt", "w") as f:
        f.write("# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {len(cameras)}\n")
        for c in sorted(cameras.values(), key=lambda c: c.id):
            f.write(f"{c.id} {c.model} {c.width} {c.height} " + " ".join(repr(float(x)) for x in c.params) + "\n")
    order = sorted(images.values(), key=(lambda im: im.name) if sort_by_name else (lambda im: im.id))
    with open(d / "images.txt", "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(images)}\n")
        for im in order:
            f.write(f"{im.id} " + " ".join(repr(float(x)) for x in im.qvec) + " " +
                    " ".join(repr(float(x)) for x in im.tvec) + f" {im.camera_id} {im.name}\n")
            f.write(" ".join(f"{x:.3f} {y:.3f} {int(p)}" for (x, y), p in zip(im.xys, im.point3D_ids)) + "\n")
    with open(d / "points3D.txt", "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {len(points.ids)}\n")
        for i, pid in enumerate(points.ids):
            x, y, z = points.xyz[i]
            r, g, b = points.rgb[i]
            iids, pidx = points.tracks[i]
            track = " ".join(f"{int(a)} {int(b_)}" for a, b_ in zip(iids, pidx))
            # float() first: under NumPy 2 the repr of a numpy scalar is "np.float64(...)", which COLMAP
            # readers (4DGaussians included) cannot parse.
            f.write(f"{int(pid)} {float(x)!r} {float(y)!r} {float(z)!r} {int(r)} {int(g)} {int(b)} "
                    f"{float(points.error[i])!r} {track}\n")


def write_points_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """ASCII-free binary PLY with float xyz, float normals and uchar colours (3DGS/4DGS init format)."""
    n = len(xyz)
    arr = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                             ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["nx"] = arr["ny"] = arr["nz"] = 0
    arr["red"], arr["green"], arr["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n +
              "".join(f"property float {c}\n" for c in ("x", "y", "z", "nx", "ny", "nz")) +
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(arr.tobytes())
