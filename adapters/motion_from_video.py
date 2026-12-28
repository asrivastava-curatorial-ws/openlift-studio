"""Video of a person → body motion (BVH) on a standard humanoid skeleton. Runs on the processor.

Environment: pose (MediaPipe Pose, Apache-2.0; its models are inside the package). Only the movement is kept: joint
positions, no picture of the person. Inputs: video. Params: start, end, smoothing (0–1), travel, fps.
Outputs: motion_path, motion_paths
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import _bvh as b
import _ol
import _video

NOSE, L_EAR, R_EAR, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 7, 8, 11, 12, 13, 14, 15, 16
L_PINKY, R_PINKY, L_INDEX, R_INDEX = 17, 18, 19, 20
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN, L_HEEL, R_HEEL, L_TOE, R_TOE = 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
FLOOR = [L_HEEL, R_HEEL, L_TOE, R_TOE]


def track(path: Path, info: dict, fps: float, start: float, seconds: float):
    """Joint positions in metres [t, 33, 3] (Y up, towards the camera = +Z), visibility, and image positions."""
    import mediapipe as mp
    s = min(1.0, 960 / max(info["width"], info["height"]))
    w, h = max(2, round(info["width"] * s / 2) * 2), max(2, round(info["height"] * s / 2) * 2)
    world, seen, image, last = [], [], [], None
    total = max(1, round((seconds or info["seconds"] - start) * fps))
    with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                min_detection_confidence=0.5, min_tracking_confidence=0.5) as net:
        for i, f in enumerate(_video.frames(path, w, h, fps, start, seconds)):
            r = net.process(np.ascontiguousarray(f))
            if r.pose_world_landmarks:
                last = (np.array([[p.x, -p.y, -p.z] for p in r.pose_world_landmarks.landmark]),
                        np.array([p.visibility for p in r.pose_world_landmarks.landmark]),
                        np.array([[p.x * w, p.y * h] for p in r.pose_landmarks.landmark]))
                world.append(last[0]); seen.append(last[1]); image.append(last[2])  # noqa: E702
            else:
                world.append(None); seen.append(None); image.append(None)  # noqa: E702
            if i % 10 == 0:
                _ol.progress(0.05 + 0.75 * min(1.0, i / total), f"Following the body: {i / fps:.1f} of {total / fps:.1f} s")
    good = [i for i, x in enumerate(world) if x is not None]
    if len(good) < max(5, 0.3 * len(world)):
        _ol.fail("No person could be followed in this video. One person, whole body in the picture, works best.")
    found = len(good) / len(world)
    a, z = good[0], good[-1] + 1                        # without the ends where nobody is there
    idx = np.array(good)

    def fill(rows, dim):
        x = np.stack([rows[i] for i in good]).reshape(len(good), -1)
        t = np.arange(a, z)
        return np.stack([np.interp(t, idx, x[:, k]) for k in range(x.shape[1])], -1).reshape(z - a, 33, *dim)
    return fill(world, (3,)), fill(seen, ()), fill(image, (2,)), found, (w, h)


def lengths_of(P: np.ndarray, seen: np.ndarray) -> dict:
    """Bone lengths in cm: the median over the frames where both ends are visible."""
    def ln(i, j, default):
        ok = (seen[:, i] > 0.6) & (seen[:, j] > 0.6)
        d = np.linalg.norm(P[:, i] - P[:, j], axis=-1)
        return float(np.median(d[ok] if ok.sum() > 4 else d)) * 100 or default
    torso = float(np.median(np.linalg.norm((P[:, L_SH] + P[:, R_SH]) / 2 - (P[:, L_HIP] + P[:, R_HIP]) / 2, axis=-1))) * 100
    hips = ln(L_HIP, R_HIP, 20) / 2
    sh = ln(L_SH, R_SH, 32) / 2
    up, fore = (ln(L_SH, L_EL, 28) + ln(R_SH, R_EL, 28)) / 2, (ln(L_EL, L_WR, 25) + ln(R_EL, R_WR, 25)) / 2
    thigh, shin = (ln(L_HIP, L_KN, 42) + ln(R_HIP, R_KN, 42)) / 2, (ln(L_KN, L_AN, 40) + ln(R_KN, R_AN, 40)) / 2
    foot = (ln(L_AN, L_TOE, 15) + ln(R_AN, R_TOE, 15)) / 2
    neck = 0.24 * torso
    side = {"LeftShoulder": 0.2 * torso, "LeftArm": max(4.0, sh - 0.2 * torso * 0.35), "LeftForeArm": up, "LeftHand": fore,
            "LeftUpLeg": hips, "LeftLeg": thigh, "LeftFoot": shin, "LeftToeBase": foot}
    return {"Spine": 0.2 * torso, "Spine1": 0.28 * torso, "Spine2": 0.32 * torso, "Neck": neck, "Head": 0.16 * torso,
            **side, **{k.replace("Left", "Right"): v for k, v in side.items()}}


def mid(P, i, j):
    return (P[:, i] + P[:, j]) / 2


def hinge(a: np.ndarray, c: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """The axis an elbow or knee bends around; for a nearly straight limb the direction it had from the body."""
    n = np.cross(a, c)
    bend = np.linalg.norm(n, axis=-1, keepdims=True)
    w = np.clip((bend - 0.12) / 0.25, 0, 1)
    fb = b.unit(fallback - (fallback * a).sum(-1, keepdims=True) * a)
    n = np.where((n * fb).sum(-1, keepdims=True) < -0.5 * bend, -n, n)      # knees and elbows do not bend backwards
    return b.unit(b.unit(n) * w + fb * (1 - w))


def solve(P: np.ndarray, sk: b.Skeleton) -> np.ndarray:
    """Global rotations [t, joints, 3, 3] that put the skeleton's bones where the tracker saw them."""
    T = len(P)
    X, Y, Z = np.eye(3)
    G = np.tile(np.eye(3), (T, len(sk.names), 1, 1))
    up = mid(P, L_SH, R_SH) - mid(P, L_HIP, R_HIP)
    hips = b.turn(X, Y, P[:, L_HIP] - P[:, R_HIP], up)
    chest = b.turn(X, Y, P[:, L_SH] - P[:, R_SH], up)
    # the head: ears give its side axis; the nose lies a little below the ears
    side = P[:, L_EAR] - P[:, R_EAR]
    nose = P[:, NOSE] - mid(P, L_EAR, R_EAR)
    head = b.turn(X, Z, side, nose) @ b.axis_rot("X", np.array(-17.0))
    names = sk.index
    G[:, names["Hips"]] = hips
    G[:, names["Spine"]] = b.between(hips, chest, 0.33)
    G[:, names["Spine1"]] = b.between(hips, chest, 0.7)
    G[:, names["Spine2"]] = chest
    G[:, names["Neck"]] = b.between(chest, head, 0.4)
    G[:, names["Head"]] = head
    for s, sg, sh, el, wr, ix, pk in (("Left", 1, L_SH, L_EL, L_WR, L_INDEX, L_PINKY), ("Right", -1, R_SH, R_EL, R_WR, R_INDEX, R_PINKY)):
        a, f = b.unit(P[:, el] - P[:, sh]), b.unit(P[:, wr] - P[:, el])
        n = hinge(a, f, np.einsum("tab,b->ta", chest, -sg * Y))
        G[:, names[f"{s}Shoulder"]] = chest
        G[:, names[f"{s}Arm"]] = b.turn(sg * X, -sg * Y, a, n)
        lower = b.turn(sg * X, -sg * Y, f, n)
        palm = P[:, ix] - P[:, pk]
        fingers = b.unit((P[:, ix] + P[:, pk]) / 2 - P[:, wr])
        hand = b.turn(sg * X, Z, fingers, palm)
        # the forearm turns with the hand (half of it), the hand does the rest
        twist = b.turn(sg * X, Z, f, palm)
        G[:, names[f"{s}ForeArm"]] = b.between(lower, twist, 0.5)
        G[:, names[f"{s}Hand"]] = hand
    for s, hp, kn, an, toe, heel in (("Left", L_HIP, L_KN, L_AN, L_TOE, L_HEEL), ("Right", R_HIP, R_KN, R_AN, R_TOE, R_HEEL)):
        a, c = b.unit(P[:, kn] - P[:, hp]), b.unit(P[:, an] - P[:, kn])
        n = hinge(a, c, np.einsum("tab,b->ta", hips, X))
        G[:, names[f"{s}UpLeg"]] = b.turn(-Y, X, a, n)
        G[:, names[f"{s}Leg"]] = b.turn(-Y, X, c, n)
        fwd = b.unit(P[:, toe] - P[:, heel])
        G[:, names[f"{s}Foot"]] = b.turn(Z, X, fwd, n)
        G[:, names[f"{s}ToeBase"]] = G[:, names[f"{s}Foot"]]
    return G


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    files = spec.input_list("video")
    if not files:
        _ol.fail("Add a video first.")
    src = files[0]
    info = _video.probe(src)
    start = max(0.0, float(p.get("start") or 0))
    end = float(p.get("end") or 0)
    seconds = max(0.0, (end if end > start else info["seconds"]) - start)
    if info["seconds"] and seconds > 180:
        _ol.warn("Only the first three minutes are used.")
        seconds = 180.0
    fps = min(30.0, round(info["fps"], 3))
    t0 = time.time()
    P, seen, image, found, size = track(src, info, fps, start, seconds)
    sigma = 0.02 * fps + 0.10 * fps * max(0.0, min(1.0, float(p.get("smoothing", 0.4))))
    P = b.smooth(P, sigma)
    legs = float(np.median(seen[:, [L_KN, R_KN, L_AN, R_AN]].min(-1)))
    if p.get("face_front", True):                    # however the camera stood: on average the figure looks at +Z
        left = (P[:, L_HIP] - P[:, R_HIP] + P[:, L_SH] - P[:, R_SH]) * [1, 0, 1]
        fwd = np.cross(b.unit(left), [0, 1.0, 0]).mean(0)
        yaw = float(np.degrees(np.arctan2(fwd[0], fwd[2])))
        P = P @ b.axis_rot("Y", np.array(-yaw)).T
        _ol.log(f"The figure looked {yaw:.0f}° away from the camera; turned to the front")
    sk = b.Skeleton.human(lengths_of(P, seen))
    G = solve(P, sk)
    if legs < 0.35:                                  # only the upper body is in the picture
        _ol.warn("The legs are not in the picture: they stand still.")
        for s in ("Left", "Right"):
            for j in ("UpLeg", "Leg", "Foot", "ToeBase"):
                yaw = G[:, 0].copy()
                f = b.unit(yaw[..., 2] * [1, 0, 1])
                G[:, sk.index[s + j]] = b.turn(np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), f, np.tile([0, 1.0, 0], (len(f), 1)))
    local = b.matrix(b.smooth(b.quat(b.to_local(sk, G)), 0.6))
    # the lowest foot stands on the floor; walking across the picture moves the figure
    root = np.zeros((len(P), 3))
    pos, _ = b.fk(sk, root, local)
    low = pos[:, [sk.index[x] for x in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")], 1].min(-1)
    root[:, 1] = b.smooth(-low, 0.05 * fps) + 2.0
    if p.get("travel", True):
        im = b.smooth(image, 0.12 * fps)
        tall = np.linalg.norm((im[:, L_SH] + im[:, R_SH]) / 2 - (im[:, L_HIP] + im[:, R_HIP]) / 2, axis=-1)
        real = np.linalg.norm(mid(P, L_SH, R_SH)[:, :2] - mid(P, L_HIP, R_HIP)[:, :2], axis=-1)
        scale = b.smooth(real / np.maximum(tall, 1.0), 0.4 * fps) * 100
        cx = (im[:, L_HIP, 0] + im[:, R_HIP, 0]) / 2 - size[0] / 2
        x = cx * scale
        far = scale / scale[0]
        root[:, 0] = b.smooth(x - x[0], 0.1 * fps)
        root[:, 2] = b.smooth(-(far - 1) * 250.0, 0.5 * fps)           # rough: a normal lens about 2.5 m away
    od = spec.out_dir("motion")
    out = od / f"{_ol.file_name(src.stem, 'motion', space='-')}.bvh"
    k = 2
    while out.exists():
        out, k = od / f"{_ol.file_name(src.stem, 'motion', space='-')}-{k}.bvh", k + 1
    b.write(out, sk, root, local, fps)
    _, back, l2, _ = b.read(out)
    got, _ = b.fk(sk, back * 0, l2)
    pairs = [("LeftForeArm", L_EL), ("LeftHand", L_WR), ("RightForeArm", R_EL), ("RightHand", R_WR), ("LeftLeg", L_KN), ("LeftFoot", L_AN),
             ("RightLeg", R_KN), ("RightFoot", R_AN)]
    hip = mid(P, L_HIP, R_HIP)
    err = np.median([np.linalg.norm(got[:, sk.index[n]] - (P[:, i] - hip) * 100, axis=-1) for n, i in pairs if legs >= 0.35 or i < 23])
    _ol.artifact("motion", out, f"{out.stem} · {len(P) / fps:.1f} s")
    _ol.metric("length", f"{len(P) / fps:.1f} s at {fps:g} frames/s")
    _ol.metric("person_found", f"{100 * found:.0f} % of the frames")
    _ol.metric("fit", f"{err:.1f} cm from the tracked joints")
    _ol.metric("seconds", round(time.time() - t0, 1))
    if found < 0.8:
        _ol.warn(f"The person was only found in {100 * found:.0f} % of the frames; the gaps are filled in.")
    _ol.output("motion_path", str(out))
    _ol.output("motion_paths", [str(out)])
    _ol.progress(1.0, f"{len(P) / fps:.1f} s of motion")


if __name__ == "__main__":
    main()
