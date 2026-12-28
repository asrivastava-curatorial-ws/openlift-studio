"""Body motion as BVH: a humanoid skeleton in T-pose, reading and writing files, forward kinematics, smoothing.

Conventions: Y up, the figure faces +Z, its left side is +X, centimetres. Rotations are 3 × 3 matrices, arrays are
[frames, joints, 3, 3]. Needs numpy only, so that Blender's Python and the tracker can both use it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# name, parent, direction in T-pose (unit), typical length in cm from the parent
HUMAN = [
    ("Hips", None, (0, 0, 0), 0.0),
    ("Spine", "Hips", (0, 1, 0), 11.0), ("Spine1", "Spine", (0, 1, 0), 13.0), ("Spine2", "Spine1", (0, 1, 0), 14.0),
    ("Neck", "Spine2", (0, 1, 0), 14.0), ("Head", "Neck", (0, 1, 0), 10.0),
    ("LeftShoulder", "Spine2", (0.35, 0.94, 0), 10.0), ("LeftArm", "LeftShoulder", (1, 0, 0), 13.0),
    ("LeftForeArm", "LeftArm", (1, 0, 0), 28.0), ("LeftHand", "LeftForeArm", (1, 0, 0), 25.0),
    ("RightShoulder", "Spine2", (-0.35, 0.94, 0), 10.0), ("RightArm", "RightShoulder", (-1, 0, 0), 13.0),
    ("RightForeArm", "RightArm", (-1, 0, 0), 28.0), ("RightHand", "RightForeArm", (-1, 0, 0), 25.0),
    ("LeftUpLeg", "Hips", (1, 0, 0), 9.5), ("LeftLeg", "LeftUpLeg", (0, -1, 0), 42.0),
    ("LeftFoot", "LeftLeg", (0, -1, 0), 41.0), ("LeftToeBase", "LeftFoot", (0, -0.35, 0.94), 15.0),
    ("RightUpLeg", "Hips", (-1, 0, 0), 9.5), ("RightLeg", "RightUpLeg", (0, -1, 0), 42.0),
    ("RightFoot", "RightLeg", (0, -1, 0), 41.0), ("RightToeBase", "RightFoot", (0, -0.35, 0.94), 15.0),
]
ENDS = {"Head": (0, 17, 0), "LeftHand": (17, 0, 0), "RightHand": (-17, 0, 0), "LeftToeBase": (0, 0, 6), "RightToeBase": (0, 0, 6)}


class Skeleton:
    def __init__(self, names, parents, offsets, ends=None):
        self.names, self.parents = list(names), list(parents)          # parents: indices, -1 for the root
        self.offsets = np.asarray(offsets, np.float64)
        self.ends = dict(ends or {})
        self.moves: dict[int, np.ndarray] = {}      # joints below the root that also move: [t, 3] in place of the offset
        self.index = {n: i for i, n in enumerate(self.names)}

    @classmethod
    def human(cls, lengths: dict | None = None) -> "Skeleton":
        names = [h[0] for h in HUMAN]
        off = []
        for n, _, d, ln in HUMAN:
            d = np.asarray(d, float)
            off.append(d / max(np.linalg.norm(d), 1e-9) * float((lengths or {}).get(n, ln)))
        return cls(names, [names.index(h[1]) if h[1] else -1 for h in HUMAN], off, ENDS)


def fk(sk: Skeleton, root: np.ndarray, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions [t, j, 3] and global rotations [t, j, 3, 3]."""
    T, J = local.shape[:2]
    pos, rot = np.zeros((T, J, 3)), np.zeros((T, J, 3, 3))
    for j in range(J):
        p = sk.parents[j]
        if p < 0:
            pos[:, j], rot[:, j] = root, local[:, j]
        else:
            pos[:, j] = pos[:, p] + np.einsum("tab,tb->ta", rot[:, p], sk.moves[j]) if j in sk.moves else \
                pos[:, p] + np.einsum("tab,b->ta", rot[:, p], sk.offsets[j])
            rot[:, j] = rot[:, p] @ local[:, j]
    return pos, rot


def rest_pose(sk: Skeleton) -> np.ndarray:
    """Joint positions [j, 3] with every rotation at zero, the root at the origin."""
    pos = np.zeros((len(sk.names), 3))
    for j, p in enumerate(sk.parents):
        if p >= 0:
            pos[j] = pos[p] + sk.offsets[j]
    return pos


def to_local(sk: Skeleton, glob: np.ndarray) -> np.ndarray:
    out = glob.copy()
    for j, p in enumerate(sk.parents):
        if p >= 0:
            out[:, j] = np.swapaxes(glob[:, p], -1, -2) @ glob[:, j]
    return out


# ----------------------------------------------------------------------------- rotations
def unit(v, eps=1e-9):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def frame(main, side):
    """[..., 3, 3] with the first column along ``main`` and the second as close as possible to ``side``."""
    a = unit(np.asarray(main, float))
    b = np.asarray(side, float)
    b = unit(b - (a * b).sum(-1, keepdims=True) * a)
    return np.stack([a, b, np.cross(a, b)], -1)


def turn(rest_main, rest_side, main, side):
    """The rotation that takes the rest directions to the seen ones."""
    r = frame(np.asarray(rest_main, float), np.asarray(rest_side, float))
    return frame(main, side) @ r.T


def quat(R: np.ndarray) -> np.ndarray:
    """Matrices → quaternions (w, x, y, z), continuous along the first axis."""
    R = np.asarray(R)
    s = R.reshape(-1, 3, 3)
    K = np.empty((len(s), 4, 4))
    m = s
    K[:, 0, 0] = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    K[:, 1, 1] = m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2]
    K[:, 2, 2] = m[:, 1, 1] - m[:, 0, 0] - m[:, 2, 2]
    K[:, 3, 3] = m[:, 2, 2] - m[:, 0, 0] - m[:, 1, 1]
    K[:, 0, 1] = K[:, 1, 0] = m[:, 2, 1] - m[:, 1, 2]
    K[:, 0, 2] = K[:, 2, 0] = m[:, 0, 2] - m[:, 2, 0]
    K[:, 0, 3] = K[:, 3, 0] = m[:, 1, 0] - m[:, 0, 1]
    K[:, 1, 2] = K[:, 2, 1] = m[:, 0, 1] + m[:, 1, 0]
    K[:, 1, 3] = K[:, 3, 1] = m[:, 0, 2] + m[:, 2, 0]
    K[:, 2, 3] = K[:, 3, 2] = m[:, 1, 2] + m[:, 2, 1]
    q = np.linalg.eigh(K)[1][:, :, -1].reshape(*R.shape[:-2], 4)
    if q.ndim > 1:
        flip = np.ones(q.shape[:-1])
        for t in range(1, len(q)):
            flip[t] = np.where((q[t] * q[t - 1]).sum(-1) * flip[t - 1] < 0, -1.0, 1.0)
        q = q * flip[..., None]
    return q


def matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(unit(q), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def between(a: np.ndarray, b: np.ndarray, x: float) -> np.ndarray:
    """Part of the way from rotation a to rotation b."""
    qa, qb = quat(a), quat(b)
    qb = np.where((qa * qb).sum(-1, keepdims=True) < 0, -qb, qb)
    return matrix(qa * (1 - x) + qb * x)


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian along time (axis 0); ``sigma`` in frames."""
    if sigma < 0.2 or len(x) < 3:
        return x
    r = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    flat = p.reshape(len(p), -1)
    return np.stack([np.convolve(flat[:, i], k, "valid") for i in range(flat.shape[1])], -1).reshape(x.shape)


# ----------------------------------------------------------------------------- files
ORDER = "ZXY"


def euler_zxy(R: np.ndarray) -> np.ndarray:
    """R = Rz · Rx · Ry → degrees (z, x, y), without jumps along time."""
    x = np.arcsin(np.clip(R[..., 2, 1], -1, 1))
    z = np.arctan2(-R[..., 0, 1], R[..., 1, 1])
    y = np.arctan2(-R[..., 2, 0], R[..., 2, 2])
    e = np.stack([z, x, y], -1)
    # the same rotation has a second set of angles: take whichever is nearer to the frame before
    if e.ndim > 1:
        for t in range(1, len(e)):
            alt = np.stack([e[t, ..., 0] + np.pi, np.pi - e[t, ..., 1], e[t, ..., 2] + np.pi], -1)
            cand = []
            for c in (e[t], alt):
                cand.append(c - 2 * np.pi * np.round((c - e[t - 1]) / (2 * np.pi)))
            d = [np.abs(c - e[t - 1]).sum(-1, keepdims=True) for c in cand]
            e[t] = np.where(d[0] <= d[1], cand[0], cand[1])
    return np.degrees(e)


def axis_rot(axis: str, deg: np.ndarray) -> np.ndarray:
    a = np.radians(deg)
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    rows = {"X": [[i, o, o], [o, c, -s], [o, s, c]], "Y": [[c, o, s], [o, i, o], [-s, o, c]], "Z": [[c, -s, o], [s, c, o], [o, o, i]]}[axis]
    return np.stack([np.stack(r, -1) for r in rows], -2)


def write(path: Path, sk: Skeleton, root: np.ndarray, local: np.ndarray, fps: float) -> Path:
    kids = {i: [j for j, p in enumerate(sk.parents) if p == i] for i in range(-1, len(sk.names))}
    out, order = ["HIERARCHY"], []

    def node(j: int, depth: int) -> None:
        t = "\t" * depth
        order.append(j)
        o = sk.offsets[j]
        out.extend([f"{t}{'ROOT' if depth == 0 else 'JOINT'} {sk.names[j]}", f"{t}{{", f"{t}\tOFFSET {o[0]:.5f} {o[1]:.5f} {o[2]:.5f}",
                    f"{t}\tCHANNELS " + ("6 Xposition Yposition Zposition " if depth == 0 else "3 ") + "Zrotation Xrotation Yrotation"])
        for k in kids[j]:
            node(k, depth + 1)
        if not kids[j]:
            e = sk.ends.get(sk.names[j], (0, 5, 0))
            out.extend([f"{t}\tEnd Site", f"{t}\t{{", f"{t}\t\tOFFSET {e[0]:.5f} {e[1]:.5f} {e[2]:.5f}", f"{t}\t}}"])
        out.append(f"{t}}}")
    node(kids[-1][0], 0)
    e = euler_zxy(local)
    out += ["MOTION", f"Frames: {len(root)}", f"Frame Time: {1 / fps:.7f}"]
    for t in range(len(root)):
        out.append(" ".join([*(f"{v:.5f}" for v in root[t]), *(f"{v:.5f}" for j in order for v in e[t, j])]))
    path = Path(path)
    path.write_text("\n".join(out) + "\n", "utf-8")
    return path


def read(path: str | Path) -> tuple[Skeleton, np.ndarray, np.ndarray, float]:
    """(skeleton, root positions, local rotations, frames per second) of any BVH file."""
    tok = Path(path).read_text("utf-8", errors="replace").split()
    names, parents, offsets, chans, ends, stack, i = [], [], [], [], {}, [], 0
    while tok[i].upper() != "MOTION":
        t = tok[i].upper()
        if t in ("ROOT", "JOINT"):
            i += 1
            n = tok[i]
            while tok[i + 1] != "{":                      # names with blanks
                i += 1
                n += "_" + tok[i]
            names.append(n.split(":")[-1])
            parents.append(stack[-1] if stack else -1)
            offsets.append((0.0, 0.0, 0.0))
            chans.append([])
            pending = len(names) - 1
        elif t == "END":
            pending = None
            i += 1
        elif t == "{":
            stack.append(pending if pending is not None else -9)
        elif t == "}":
            stack.pop()
        elif t == "OFFSET":
            v = tuple(float(x) for x in tok[i + 1:i + 4])
            if stack[-1] == -9:
                ends[names[stack[-2]]] = v
            else:
                offsets[stack[-1]] = v
            i += 3
        elif t == "CHANNELS":
            n = int(tok[i + 1])
            chans[stack[-1]] = [c.lower() for c in tok[i + 2:i + 2 + n]]
            i += 1 + n
        i += 1
    j = next(k for k in range(i, i + 20) if tok[k].lower() == "frames:")
    T = int(tok[j + 1])
    k = next(k for k in range(j, j + 20) if tok[k].lower() == "time:")
    dt = float(tok[k + 1])
    width = sum(len(c) for c in chans)
    data = np.asarray(tok[k + 2:k + 2 + T * width], np.float64).reshape(T, width)
    sk = Skeleton(names, parents, offsets, ends)
    root, local, c = np.zeros((T, 3)), np.tile(np.eye(3), (T, len(names), 1, 1)), 0
    for n, ch in enumerate(chans):
        R, moved = np.tile(np.eye(3), (T, 1, 1)), np.tile(np.asarray(offsets[n]), (T, 1))
        for x in ch:
            v = data[:, c]
            c += 1
            if x.endswith("position"):
                moved[:, "xyz".index(x[0])] = v
            else:
                R = R @ axis_rot(x[0].upper(), v)
        local[:, n] = R
        if sk.parents[n] < 0:
            root = moved
        elif any(x.endswith("position") for x in ch):
            sk.moves[n] = moved
    return sk, root, local, 1.0 / max(dt, 1e-6)
