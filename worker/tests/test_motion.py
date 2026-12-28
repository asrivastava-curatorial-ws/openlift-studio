"""Body motion: reading and writing BVH, recognising skeletons, and moving a motion to another figure. numpy and SciPy only."""
from __future__ import annotations

import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from conftest import ADAPTERS

sys.path.insert(0, str(ADAPTERS))
import _bvh as b  # noqa: E402
import _humanoid as h  # noqa: E402
import _retarget as r  # noqa: E402

RNG = np.random.default_rng(4)


def motion(sk, n=24, spread=35.0):
    """Smooth random turning of every joint and a walk forwards."""
    t = np.linspace(0, 2 * np.pi, n)[:, None, None]
    phase, size = RNG.uniform(0, 6, (1, len(sk.names), 3)), RNG.uniform(-spread, spread, (1, len(sk.names), 3))
    local = R.from_euler("ZXY", (np.sin(t + phase) * size).reshape(-1, 3), degrees=True).as_matrix().reshape(n, len(sk.names), 3, 3)
    root = np.stack([0 * t[:, 0, 0], 92 + 2 * np.sin(t[:, 0, 0]), 40 * t[:, 0, 0]], -1)
    return root, local


def test_bvh_written_and_read_again(tmp_path):
    sk = b.Skeleton.human()
    root, local = motion(sk)
    f = b.write(tmp_path / "a.bvh", sk, root, local, 30.0)
    sk2, root2, local2, fps = b.read(f)
    p1, _ = b.fk(sk, root, local)
    p2, _ = b.fk(sk2, root2, local2)
    order = [sk2.index[n] for n in sk.names]
    assert round(fps) == 30 and np.abs(p1 - p2[:, order]).max() < 2e-3                 # centimetres


def test_the_angles_mean_what_bvh_says():
    """Channels Zrotation Xrotation Yrotation: the matrices multiply in that order (SciPy's intrinsic ZXY)."""
    M = R.random(200, random_state=1).as_matrix()
    e = b.euler_zxy(M)
    assert np.abs(R.from_euler("ZXY", e, degrees=True).as_matrix() - M).max() < 1e-6


def test_a_file_whose_hips_move_separately_from_the_root(tmp_path):
    """Many motion libraries have a root on the floor and put the walk on the hips joint below it."""
    f = tmp_path / "x.bvh"
    f.write_text("HIERARCHY\nROOT Root\n{\nOFFSET 0 0 0\nCHANNELS 3 Zrotation Xrotation Yrotation\nJOINT Hips\n{\nOFFSET 0 0 0\n"
                 "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\nJOINT Spine\n{\nOFFSET 0 10 0\n"
                 "CHANNELS 3 Zrotation Xrotation Yrotation\nEnd Site\n{\nOFFSET 0 5 0\n}\n}\n}\n}\nMOTION\nFrames: 2\nFrame Time: 0.05\n"
                 "0 0 0 1 90 2 0 0 0 0 0 0\n0 0 0 1 91 7 0 0 0 90 0 0\n")
    sk, root, local, fps = b.read(f)
    pos, _ = b.fk(sk, root, local)
    assert fps == pytest.approx(20) and pos[:, 1].tolist() == [[1, 90, 2], [1, 91, 7]] and pos[1, 2].tolist() == [1, 101, 7]
    assert b.rest_pose(sk).tolist() == [[0, 0, 0], [0, 0, 0], [0, 10, 0]], "the rest pose comes from the offsets, not from the first frame"


NAMES = {
    "Mixamo": lambda s: "mixamorig:" + s,
    "Unreal": lambda s: {"Hips": "pelvis", "Spine": "spine_01", "Spine1": "spine_02", "Spine2": "spine_03", "Neck": "neck_01", "Head": "head",
                         "Shoulder": "clavicle", "Arm": "upperarm", "ForeArm": "lowerarm", "Hand": "hand", "UpLeg": "thigh", "Leg": "calf",
                         "Foot": "foot", "ToeBase": "ball"}[s.replace("Left", "").replace("Right", "")] + ("_l" if "Left" in s else "_r" if "Right" in s else ""),
    "VRM": lambda s: {"Hips": "J_Bip_C_Hips", "Spine": "J_Bip_C_Spine", "Spine1": "J_Bip_C_Chest", "Spine2": "J_Bip_C_UpperChest", "Neck": "J_Bip_C_Neck",
                      "Head": "J_Bip_C_Head", "Shoulder": "Shoulder", "Arm": "UpperArm", "ForeArm": "LowerArm", "Hand": "Hand", "UpLeg": "UpperLeg",
                      "Leg": "LowerLeg", "Foot": "Foot", "ToeBase": "ToeBase"}[s.replace("Left", "").replace("Right", "")].join(
                          ("J_Bip_L_", "") if "Left" in s else ("J_Bip_R_", "") if "Right" in s else ("", "")),
    "Rigify": lambda s: {"Hips": "spine", "Spine": "spine.001", "Spine1": "spine.002", "Spine2": "spine.003", "Neck": "spine.004", "Head": "spine.006",
                         "Shoulder": "shoulder", "Arm": "upper_arm", "ForeArm": "forearm", "Hand": "hand", "UpLeg": "thigh", "Leg": "shin",
                         "Foot": "foot", "ToeBase": "toe"}[s.replace("Left", "").replace("Right", "")] + (".L" if "Left" in s else ".R" if "Right" in s else ""),
    "no names": lambda s: "bone",
}


@pytest.mark.parametrize("scheme", list(NAMES))
@pytest.mark.parametrize("heading", [0, 90, 200])
def test_figures_are_recognised(scheme, heading):
    sk = b.Skeleton.human()
    names = [NAMES[scheme](n) for n in sk.names]
    if scheme == "no names":
        names = [f"bone_{i}" for i in range(len(names))]
    turn = R.from_euler("Y", heading, degrees=True).as_matrix()
    m = h.find(names, sk.parents, b.rest_pose(sk) @ turn.T)
    limbs = [s + k for s in ("Left", "Right") for k in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot")]
    assert m, scheme
    assert {k: m.get(k) for k in ["Hips", *limbs]} == {k: sk.index[k] for k in ["Hips", *limbs]}


def test_no_figure_is_not_mistaken_for_one():
    assert not h.find(["a", "b", "c"], [-1, 0, 1], np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0.0]]))


def test_a_motion_on_a_figure_with_other_proportions_and_rest_pose():
    """Long arms, short legs, A-pose, Z up, turned round: every limb must point where it points in the motion."""
    src = b.Skeleton.human()
    root, local = motion(src, spread=25)
    dst = b.Skeleton.human({"LeftArm": 40, "RightArm": 40, "LeftLeg": 30, "RightLeg": 30, "Spine1": 20})
    for side, s in (("Left", -1), ("Right", 1)):                      # arms down by 50 degrees
        a = R.from_euler("Z", 50 * s, degrees=True).as_matrix()
        for k in ("ForeArm", "Hand"):
            dst.offsets[dst.index[side + k]] = a @ dst.offsets[dst.index[side + k]]
    pos0 = b.rest_pose(dst) / 100
    to_z = R.from_euler("X", 90, degrees=True).as_matrix() @ R.from_euler("Y", 130, degrees=True).as_matrix()
    rest = np.tile(np.eye(4), (len(dst.names), 1, 1))
    rest[:, :3, 3] = pos0 @ to_z.T
    rest[:, :3, :3] = R.random(len(dst.names), random_state=3).as_matrix()          # bones with any axes of their own
    out = r.retarget(src, root, local, dst.names, dst.parents, rest, up=(0, 0, 1))
    # the pose as an engine would build it from the result
    T, J = len(root), len(dst.names)
    G, P = np.zeros((T, J, 3, 3)), np.zeros((T, J, 3))
    Q = b.matrix(out["quats"].reshape(-1, 4)).reshape(T, J, 3, 3)
    for j, p in enumerate(dst.parents):
        if p < 0:
            G[:, j], P[:, j] = rest[j, :3, :3] @ Q[:, j], rest[j, :3, 3]
        else:
            rel = np.linalg.inv(rest[p]) @ rest[j]
            G[:, j] = G[:, p] @ rel[:3, :3] @ Q[:, j]
            P[:, j] = P[:, p] + np.einsum("tab,b->ta", G[:, p], rel[:3, 3])
    pos, _ = b.fk(src, root, local)
    m = h.find(src.names, src.parents, b.rest_pose(src))
    M = h.basis(out["map"], rest[:, :3, 3], (0, 0, 1)) @ h.basis(m, b.rest_pose(src)).T
    worst = 0.0
    for s in ("Left", "Right"):
        for a, c in (("Arm", "ForeArm"), ("ForeArm", "Hand"), ("UpLeg", "Leg"), ("Leg", "Foot")):
            d1 = b.unit(P[:, dst.index[s + c]] - P[:, dst.index[s + a]])
            d2 = b.unit(pos[:, src.index[s + c]] - pos[:, src.index[s + a]]) @ M.T
            worst = max(worst, float(np.degrees(np.arccos(np.clip((d1 * d2).sum(-1), -1, 1))).max()))
    assert worst < 0.1, f"a limb is off by {worst:.1f} degrees"
    walked = np.linalg.norm(out["world_move"][-1] - out["world_move"][0])
    stride = np.linalg.norm((root[-1] - root[0]) / 100)
    assert 0.6 < walked / stride < 1.0, "shorter legs walk a shorter way"
    still = r.retarget(src, root, local, dst.names, dst.parents, rest, up=(0, 0, 1), in_place=True)["world_move"]
    assert np.ptp(still @ np.array([[1, 0], [0, 1], [0, 0]]), axis=0).max() < 1e-9 and np.ptp(still[:, 2]) > 0.01, "in place: only up and down"


@pytest.mark.skipif(not __import__("os").environ.get("OPENLIFT_TEST_BLENDER_PY"), reason="set OPENLIFT_TEST_BLENDER_PY to a Python with bpy")
def test_two_motions_on_the_mannequin(tmp_path):
    """The whole Motion → Character step with Blender: one skinned figure, every motion a clip of its own."""
    import json
    import os
    import subprocess
    sk = b.Skeleton.human()
    files = []
    for name in ("wave", "walk"):
        root, local = motion(sk, n=30)
        files.append(str(b.write(tmp_path / f"{name}.bvh", sk, root, local, 30.0)))
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "spec.json").write_text(json.dumps({"job_dir": str(tmp_path), "step_dir": str(tmp_path / "s"), "inputs": {"motion": files}, "params": {},
                                                          "outputs": {}, "models": {}}))
    r = subprocess.run([os.environ["OPENLIFT_TEST_BLENDER_PY"], "-u", str(ADAPTERS / "animate_character.py"), str(tmp_path / "s" / "spec.json")],
                       capture_output=True, text=True)
    ev = [json.loads(x[5:]) for x in r.stdout.splitlines() if x.startswith("@@OL ")]
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
    art = next(e for e in ev if e["type"] == "artifact" and e["path"].endswith(".glb"))
    data = open(art["path"], "rb").read()
    doc = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")])
    assert art["animated"] and sorted(a["name"] for a in doc["animations"]) == ["walk", "wave"] and doc["skins"]
