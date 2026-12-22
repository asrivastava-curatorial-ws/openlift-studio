"""Gaussian splat files: read PLY / SPZ / .splat, clean up, write PLY and SPZ.

Pure numpy (+ scipy for neighbour queries), so it runs in the light CAD environment, without a GPU.
Arrays follow the 3DGS PLY conventions: means [N,3], scales [N,3] (log), quats [N,4] (w,x,y,z),
opacities [N] (logit), sh0 [N,3] (DC coefficient), shN [N,K,3] (higher bands, coefficient-major).

SPZ is Niantic's open compressed format (MIT, github.com/nianticlabs/spz): a gzip stream with a 16-byte
header and quantised attributes, about a tenth of a PLY. Files written here are version 3 (rotations as
"smallest three", ~10 bits each) and keep the PLY's axes as they are (OpenLift's viewers show both alike).
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

SPZ_MAGIC = 0x5053474E          # "NGSP"
SH_C0 = 0.28209479177387814
COLOR_SCALE = 0.15               # SPZ stores the DC colour as dc * 0.15 + 0.5
SH_DIM = {0: 0, 1: 3, 2: 8, 3: 15}


def sh_degree(k: int) -> int:
    for d, n in SH_DIM.items():
        if n == k:
            return d
    raise ValueError(f"{k} spherical-harmonics coefficients per channel is not a valid degree")


def count(g: dict) -> int:
    return int(g["means"].shape[0])


def subset(g: dict, keep: np.ndarray) -> dict:
    return {k: (v[keep] if isinstance(v, np.ndarray) and v.shape[:1] == g["means"].shape[:1] else v) for k, v in g.items()}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# --------------------------------------------------------------------------- reading
def load(path: str | Path) -> dict:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".ply":
        import _ol
        g = _ol.read_ply_gaussians(path)
    elif ext == ".spz":
        g = read_spz(path)
    elif ext == ".splat":
        g = read_antimatter_splat(path)
    else:
        raise ValueError(f"{path.name}: only .ply, .spz and .splat Gaussian splats can be read here")
    g["sh0"] = np.asarray(g["sh0"], np.float32).reshape(-1, 3)
    if g.get("shN") is None:
        g["shN"] = np.zeros((count(g), 0, 3), np.float32)
    return g


def read_spz(path: str | Path) -> dict:
    raw = gzip.decompress(Path(path).read_bytes())
    magic, version, n, deg, frac, flags, _ = struct.unpack_from("<IIIBBBB", raw, 0)
    if magic != SPZ_MAGIC:
        raise ValueError("not an SPZ file (bad magic)")
    if version not in (1, 2, 3):
        raise ValueError(f"SPZ version {version} is not supported here (1–3 are)")
    off = 16
    if version == 1:
        pos = np.frombuffer(raw, "<f2", n * 3, off).astype(np.float32).reshape(n, 3)
        off += n * 6
    else:
        b = np.frombuffer(raw, np.uint8, n * 9, off).reshape(n * 3, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - (1 << 24), v)
        pos = (v.astype(np.float64) / (1 << frac)).astype(np.float32).reshape(n, 3)
        off += n * 9
    alpha = np.frombuffer(raw, np.uint8, n, off).astype(np.float64) / 255.0
    off += n
    col = np.frombuffer(raw, np.uint8, n * 3, off).astype(np.float64).reshape(n, 3)
    off += n * 3
    sc = np.frombuffer(raw, np.uint8, n * 3, off).astype(np.float64).reshape(n, 3)
    off += n * 3
    if version == 3:
        packed = np.frombuffer(raw, "<u4", n, off).astype(np.uint64)
        off += n * 4
        quats = _unpack_smallest_three(packed)
    else:
        r = np.frombuffer(raw, np.uint8, n * 3, off).astype(np.float64).reshape(n, 3)
        off += n * 3
        xyz = r / 127.5 - 1.0
        w = np.sqrt(np.clip(1.0 - (xyz ** 2).sum(1), 0.0, 1.0))
        quats = np.concatenate([w[:, None], xyz], 1)
    k = SH_DIM.get(deg, 0)
    if k:
        sh = np.frombuffer(raw, np.uint8, n * k * 3, off).astype(np.float64).reshape(n, k, 3)
        shN = ((sh - 128.0) / 128.0).astype(np.float32)
    else:
        shN = np.zeros((n, 0, 3), np.float32)
    return {
        "means": pos,
        "opacities": logit(alpha).astype(np.float32),
        "sh0": ((col / 255.0 - 0.5) / COLOR_SCALE).astype(np.float32),
        "scales": (sc / 16.0 - 10.0).astype(np.float32),
        "quats": quats.astype(np.float32),
        "shN": shN,
    }


def _unpack_smallest_three(packed: np.ndarray) -> np.ndarray:
    """SPZ v3 rotations: 2 bits index of the largest component, three 9-bit magnitudes + sign bits."""
    n = len(packed)
    out = np.zeros((n, 4))           # x, y, z, w order inside SPZ
    largest = (packed >> np.uint64(30)).astype(np.int64)
    mask = (1 << 9) - 1
    sqrt1_2 = np.sqrt(0.5)
    vals = packed.copy()
    sum_sq = np.zeros(n)
    for i in range(3, -1, -1):
        sel = largest != i
        mag = (vals & np.uint64(mask)).astype(np.float64)
        neg = ((vals >> np.uint64(9)) & np.uint64(1)).astype(bool)
        v = sqrt1_2 * mag / mask
        v = np.where(neg, -v, v)
        out[sel, i] = v[sel]
        sum_sq += np.where(sel, v * v, 0.0)
        vals = np.where(sel, vals >> np.uint64(10), vals)
    out[np.arange(n), largest] = np.sqrt(np.clip(1.0 - sum_sq, 0.0, 1.0))
    return np.stack([out[:, 3], out[:, 0], out[:, 1], out[:, 2]], 1)   # → w, x, y, z


def read_antimatter_splat(path: str | Path) -> dict:
    """antimatter15 .splat: 32 bytes per splat (position f32×3, scale f32×3 linear, RGBA u8, quat u8×4 wxyz)."""
    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    n = len(data) // 32
    rec = data[: n * 32].reshape(n, 32)
    f = rec[:, :24].copy().view("<f4").reshape(n, 6)
    rgba = rec[:, 24:28].astype(np.float64) / 255.0
    q = (rec[:, 28:32].astype(np.float64) - 128.0) / 128.0
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    return {
        "means": f[:, :3].astype(np.float32),
        "scales": np.log(np.maximum(f[:, 3:6], 1e-9)).astype(np.float32),
        "sh0": ((rgba[:, :3] - 0.5) / SH_C0).astype(np.float32),
        "opacities": logit(rgba[:, 3]).astype(np.float32),
        "quats": q.astype(np.float32),
        "shN": np.zeros((n, 0, 3), np.float32),
    }


# --------------------------------------------------------------------------- writing
def write_ply(path: str | Path, g: dict) -> int:
    import _ol
    shN = g.get("shN")
    return _ol.write_ply_gaussians(Path(path), g["means"], g["scales"], g["quats"], g["opacities"], g["sh0"],
                                   shN if shN is not None and shN.size else None)


def _u8(x) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _pack_smallest_three(q_wxyz: np.ndarray) -> np.ndarray:
    """SPZ v3 rotation: index of the largest component (2 bits) + three signed 9-bit magnitudes."""
    q = np.stack([q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 3], q_wxyz[:, 0]], 1)       # → x, y, z, w
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    largest = np.argmax(np.abs(q), axis=1)
    negate = q[np.arange(len(q)), largest] < 0
    mask = (1 << 9) - 1
    comp = largest.astype(np.uint64)
    for i in range(4):
        sel = largest != i
        neg = ((q[:, i] < 0) ^ negate).astype(np.uint64)
        mag = np.floor(mask * (np.abs(q[:, i]) / np.sqrt(0.5)) + 0.5).clip(0, mask).astype(np.uint64)
        comp = np.where(sel, (comp << np.uint64(10)) | (neg << np.uint64(9)) | mag, comp)
    return comp.astype("<u4")


def write_spz(path: str | Path, g: dict, max_degree: int = 3, fractional_bits: int = 12, version: int = 3) -> int:
    n = count(g)
    shN = g.get("shN")
    deg = min(sh_degree(shN.shape[1]) if shN is not None else 0, max_degree)
    k = SH_DIM[deg]
    means = np.asarray(g["means"], np.float64)
    extent = float(np.abs(means).max()) if n else 0.0
    # 24-bit fixed point: keep the whole scene inside ±2^23 steps
    while fractional_bits > 4 and extent * (1 << fractional_bits) >= (1 << 23) - 1:
        fractional_bits -= 1
    fixed = np.rint(means * (1 << fractional_bits)).astype(np.int64).reshape(-1) & 0xFFFFFF
    pos = np.stack([fixed & 0xFF, (fixed >> 8) & 0xFF, (fixed >> 16) & 0xFF], 1).astype(np.uint8)
    alpha = _u8(sigmoid(g["opacities"]).reshape(-1) * 255.0)
    col = _u8(np.asarray(g["sh0"], np.float64).reshape(n, 3) * (COLOR_SCALE * 255.0) + 0.5 * 255.0)
    scl = _u8((np.asarray(g["scales"], np.float64) + 10.0) * 16.0)
    q = np.asarray(g["quats"], np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    if version >= 3:
        rot = _pack_smallest_three(q)
    else:
        q = np.where(q[:, :1] < 0, -q, q)                   # w ≥ 0, then store x, y, z
        rot = _u8(q[:, 1:4] * 127.5 + 127.5)
    parts = [struct.pack("<IIIBBBB", SPZ_MAGIC, 3 if version >= 3 else 2, n, deg, fractional_bits, 0, 0), pos.tobytes(),
             alpha.tobytes(), col.tobytes(), scl.tobytes(), rot.tobytes()]
    if k:
        sh = np.asarray(shN[:, :k, :], np.float64)
        qv = np.rint(sh * 128.0 + 128.0)
        bucket = np.full((k, 1), 16.0)
        bucket[:3] = 8.0                                        # degree 1 keeps 5 bits, higher bands 4
        qv = np.floor((qv + bucket / 2) / bucket) * bucket
        parts.append(_u8(qv).tobytes())
    Path(path).write_bytes(gzip.compress(b"".join(parts), compresslevel=9, mtime=0))
    return n


# --------------------------------------------------------------------------- clean-up
def finite_mask(g: dict) -> np.ndarray:
    keep = np.isfinite(g["means"]).all(1) & np.isfinite(g["scales"]).all(1) & np.isfinite(g["quats"]).all(1)
    keep &= np.isfinite(g["opacities"]).reshape(-1) & np.isfinite(g["sh0"]).all(1)
    return keep


def robust_centre(means: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    return np.median(means, axis=0) if weights is None else np.array(
        [np.average(means[:, i], weights=weights) for i in range(3)])


FLOATER_GROUPS = {"light": (0.001, 5), "normal": (0.01, 20), "strong": (0.05, 50)}


def floaters_mask(means: np.ndarray, scales: np.ndarray, strength: str = "normal", k: int = 10,
                  info: dict | None = None) -> np.ndarray:
    """Find floaters: splats, or small groups of them, that touch nothing else.

    Two splats touch when their centres are closer than the sum of their radii (2.5 σ along the
    longest axis; ``scales`` are the PLY's log-scales). Touching splats form groups, and a group much
    smaller than the largest one is a floater: light, normal and strong drop groups under 0.1 %, 1 % and
    5 % of the largest (and at least 5, 20 or 50 splats). A spacing threshold would also drop sparse
    regions of large splats, which is how training covers smooth, plain surfaces; these touch the rest
    and are kept.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pts = np.asarray(means, np.float64)
    n = len(pts)
    if n < k + 2:
        return np.ones(n, bool)
    frac, floor = FLOATER_GROUPS.get(strength, FLOATER_GROUPS["normal"])
    radius = 2.5 * np.exp(np.asarray(scales, np.float64)).max(1)
    tree = cKDTree(pts)
    rows, cols = [], []
    for a in range(0, n, 500_000):                     # in chunks: neighbour lists of millions of splats are big
        b = min(n, a + 500_000)
        d, idx = tree.query(pts[a:b], k=k + 1, workers=-1)
        d, idx = d[:, 1:], idx[:, 1:]
        i, j = np.nonzero(d < radius[a:b, None] + radius[idx])
        rows.append((i + a).astype(np.int32))
        cols.append(idx[i, j].astype(np.int32))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n))
    groups, labels = connected_components(graph, directed=True, connection="weak")
    sizes = np.bincount(labels, minlength=groups)
    min_size = max(floor, frac * sizes.max())
    if info is not None:
        info.update(groups=int(groups), floater_groups=int((sizes < min_size).sum()),
                    smallest_kept_group=int(np.ceil(min_size)))
    return sizes[labels] >= min_size


def giant_mask(g: dict, factor: float = 40.0) -> np.ndarray:
    """Drop splats far larger than the rest (sky blobs, smears from bad views)."""
    s = np.exp(np.asarray(g["scales"], np.float64)).max(1)
    return s <= np.median(s) * factor


def crop_mask(means: np.ndarray, mode: str, radius: float = 0.0, box: list[float] | None = None,
              core: float = 0.97) -> np.ndarray:
    n = len(means)
    if mode == "none" or n == 0:
        return np.ones(n, bool)
    c = robust_centre(means)
    if mode == "box":
        if not box or len(box) != 6:
            raise ValueError("A crop box needs six numbers: min x, y, z, max x, y, z")
        lo, hi = np.minimum(box[:3], box[3:]), np.maximum(box[:3], box[3:])
        return np.all((means >= lo) & (means <= hi), 1)
    dist = np.linalg.norm(means - c, axis=1)
    if mode == "sphere":
        if radius <= 0:
            raise ValueError("A crop sphere needs a radius above 0")
        return dist <= radius
    # auto: keep the dense core — everything within a little more than the distance that holds most splats
    r = np.quantile(dist, core) * 1.15
    return dist <= r


def plane_mask(means: np.ndarray, thickness: float = 0.0, iters: int = 400, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Remove the dominant plane (a table, turntable or floor) and everything on its far side.

    RANSAC finds the plane holding the most splats; splats within the band and on the side holding fewer
    splats are dropped. Without a given thickness, the search band is 1 % of the scene's size (2nd–98th
    percentile, so stray splats do not widen it) and the final band is the plane's own measured
    thickness, so an object standing on the table loses only a thin slice. Returns the keep mask and a
    short report.
    """
    rng = np.random.default_rng(seed)
    n = len(means)
    if n < 50:
        return np.ones(n, bool), {"plane": None}
    ext = float((np.percentile(means, 98, axis=0) - np.percentile(means, 2, axis=0)).max())
    band = thickness if thickness > 0 else ext * 0.01
    sample = means if n <= 200_000 else means[rng.choice(n, 200_000, replace=False)]
    best = (0, None, None)
    for _ in range(iters):
        p = sample[rng.choice(len(sample), 3, replace=False)]
        nrm = np.cross(p[1] - p[0], p[2] - p[0])
        ln = np.linalg.norm(nrm)
        if ln < 1e-12:
            continue
        nrm /= ln
        d = (sample - p[0]) @ nrm
        inl = int((np.abs(d) < band).sum())
        if inl > best[0]:
            best = (inl, nrm, p[0])
    if best[1] is None or best[0] < 0.05 * len(sample):
        return np.ones(n, bool), {"plane": None}
    nrm, origin = best[1], best[2]
    # refine with a least-squares fit of the inliers
    d = (means - origin) @ nrm
    inl = means[np.abs(d) < band]
    centre = inl.mean(0)
    _, _, vt = np.linalg.svd(inl - centre, full_matrices=False)
    nrm = vt[2] / np.linalg.norm(vt[2])
    d = (means - centre) @ nrm
    if thickness <= 0:
        res = d[np.abs(d) < band]
        spread = 1.4826 * np.median(np.abs(res - np.median(res)))
        band = float(np.clip(4 * spread, ext * 0.002, band))
    above, below = int((d > band).sum()), int((d < -band).sum())
    if below > above:                      # keep the side with more splats: the object
        nrm, d = -nrm, -d
    keep = d > band
    return keep, {"plane": {"normal": [round(float(x), 5) for x in nrm], "point": [round(float(x), 5) for x in centre],
                            "band": float(band), "on_plane": int((np.abs(d) <= band).sum()), "beyond": int((d < -band).sum())}}


def reduce_sh(g: dict, degree: int) -> dict:
    shN = g.get("shN")
    if shN is None:
        return g
    k = SH_DIM[max(0, min(3, degree))]
    out = dict(g)
    out["shN"] = shN[:, :k, :] if shN.shape[1] > k else shN
    return out
