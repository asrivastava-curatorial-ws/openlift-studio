"""Move a motion from one skeleton to another with other proportions, names and rest pose (T or A). numpy only."""

from __future__ import annotations

import numpy as np

import _bvh as b
import _humanoid as h

NEXT = {"Arm": "ForeArm", "ForeArm": "Hand", "UpLeg": "Leg", "Leg": "Foot"}


def least_turn(a: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The smallest rotation that takes direction a to direction c."""
    a, c = b.unit(a), b.unit(c)
    v, d = np.cross(a, c), float(a @ c)
    if d < -0.9999:
        s = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
        s = b.unit(s)
        return 2 * np.outer(s, s) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + d)


def retarget(sk: b.Skeleton, root: np.ndarray, local: np.ndarray, names: list[str], parents: list[int], rest: np.ndarray,
             up=(0.0, 0.0, 1.0), in_place: bool = False) -> dict:
    """``rest`` [bones, 4, 4]: the character's bones in their rest pose, in its own space with ``up``.

    Returns {"quats": [t, bones, 4] rotations relative to the rest pose, "hips": index, "move": [t, 3], "map": …}.
    Bones that have no counterpart keep their rest pose relative to their parent."""
    T = len(root)
    s_rest = b.rest_pose(sk)
    ms = h.find(sk.names, sk.parents, s_rest)
    if not ms:
        raise ValueError("The motion file has no two-legged figure with arms.")
    heads, Rt = rest[:, :3, 3], rest[:, :3, :3]
    up = np.asarray(up, float)
    # the shape search wants Y up
    to_y = b.frame(np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0]), up).T
    mt = h.find(names, parents, heads @ to_y.T)
    if not mt:
        raise ValueError("no figure")
    pos, G = b.fk(sk, root, local)
    M = h.basis(mt, heads, up) @ h.basis(ms, s_rest).T
    want: dict[int, np.ndarray] = {}

    def turned(j):                                       # how far the source joint has turned, in the character's space
        return M @ G[:, j] @ M.T

    want[mt["Hips"]] = turned(ms["Hips"]) @ Rt[mt["Hips"]]
    chain_s = [ms["Hips"], *ms["spine"]]
    for i, j in enumerate(mt["spine"]):
        f = (i + 1) / len(mt["spine"]) * (len(chain_s) - 1)
        a = min(int(f), len(chain_s) - 1)
        c = min(a + 1, len(chain_s) - 1)
        want[j] = b.between(turned(chain_s[a]), turned(chain_s[c]), f - a) @ Rt[j]
    for k in ("Neck", "Head"):
        if k in mt and k in ms:
            want[mt[k]] = turned(ms[k]) @ Rt[mt[k]]
    flat = np.eye(3) - np.outer(up, up)
    for s in ("Left", "Right"):
        align = {}
        for k, nx in NEXT.items():
            if all(s + x in m for x in (k, nx) for m in (mt, ms)):
                align[k] = least_turn(heads[mt[s + nx]] - heads[mt[s + k]], M @ (s_rest[ms[s + nx]] - s_rest[ms[s + k]]))
        align["Hand"] = align.get("ForeArm", np.eye(3))
        foot = np.eye(3)                                 # a foot is flat on the floor in both rest poses: only its direction may differ
        if all(s + x in m for x in ("Foot", "ToeBase") for m in (mt, ms)):
            d1, d2 = flat @ (heads[mt[s + "ToeBase"]] - heads[mt[s + "Foot"]]), flat @ (M @ (s_rest[ms[s + "ToeBase"]] - s_rest[ms[s + "Foot"]]))
            if min(np.linalg.norm(d1), np.linalg.norm(d2)) > 1e-6 and float(b.unit(d1) @ b.unit(d2)) > 0:
                foot = least_turn(d1, d2)
        align["Foot"] = align["ToeBase"] = foot
        for k in h.LIMBS:
            if s + k in mt and s + k in ms:
                want[mt[s + k]] = turned(ms[s + k]) @ align.get(k, np.eye(3)) @ Rt[mt[s + k]]

    pose = np.zeros((T, len(names), 3, 3))
    quats = np.zeros((T, len(names), 4))
    done: set[int] = set()

    def place(j: int) -> None:
        if j in done:
            return
        p = parents[j]
        if p >= 0:
            place(p)
        rel = Rt[p].T @ Rt[j] if p >= 0 else Rt[j]
        base = pose[:, p] @ rel if p >= 0 else np.tile(rel, (T, 1, 1))
        pose[:, j] = want.get(j, base)
        quats[:, j] = b.quat(np.swapaxes(base, -1, -2) @ pose[:, j])
        done.add(j)
    for j in range(len(names)):
        place(j)

    # how high the hips are above the floor, in both figures
    feet_s = [ms[s + k] for s in ("Left", "Right") for k in ("ToeBase", "Foot") if s + k in ms]
    feet_t = [mt[s + k] for s in ("Left", "Right") for k in ("ToeBase", "Foot") if s + k in mt]
    hs = s_rest[ms["Hips"], 1] - s_rest[feet_s, 1].min()
    ht = heads[mt["Hips"]] @ up - (heads[feet_t] @ up).min()
    scale = ht / hs if hs > 1e-6 else 1.0
    floor = float(np.percentile(pos[:, feet_s, 1].min(-1), 5))
    hip = pos[:, ms["Hips"]]
    delta = hip - np.array([hip[0, 0], floor + hs, hip[0, 2]])
    if in_place:
        delta = delta * [0, 1, 0]
    move = (delta * scale) @ M.T
    hips = mt["Hips"]
    p = parents[hips]
    # the bones above the hips stay in their rest pose, so the move is expressed in the hips' own rest frame
    del p
    return {"quats": quats, "hips": hips, "move": move @ Rt[hips], "map": mt, "pose": pose, "world_move": move}
