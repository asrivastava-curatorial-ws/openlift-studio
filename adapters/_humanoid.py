"""Which bone is which: finds hips, spine, arms and legs in any skeleton, by name (Mixamo, VRM, Unreal, Rigify, SOMA …)
or, when the names say nothing (UniRig's bone_0, bone_1 …), by shape.

Input: names, parent indices and joint positions with Y up. Needs numpy only.
"""

from __future__ import annotations

import re

import numpy as np

LIMBS = ["Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase"]
MUST = ["Hips", "LeftArm", "LeftForeArm", "RightArm", "RightForeArm", "LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg"]


def side_of(name: str) -> str:
    n = name.split(":")[-1]
    if re.search(r"left|(^|[_.\- ])l([_.\- ]|$)|_L_|[a-z]L$", n, re.I if "left" in n.lower() else 0) or re.search(r"(^|[_.\- ])l([_.\- ]|$)", n.lower()):
        return "Left"
    if "right" in n.lower() or re.search(r"(^|[_.\- ])r([_.\- ]|$)", n.lower()) or re.search(r"[a-z]R$", n):
        return "Right"
    return ""


def kind_of(name: str) -> str:
    n = re.sub(r"[^a-z]", "", re.sub(r"left|right", "", name.split(":")[-1].lower()))
    n = re.sub(r"^(mixamorig|jbip[clr]|jbip|bip|def|org|mch|ccbase|bn)", "", n)
    for kind, pat in (
            ("skip", r"twist|roll|^ik|ik$|pole|target|helper|end$|nub|thumb|index|middle|ring|pinky|little|finger|metacarp|eye|jaw|tongue|teeth|hair|breast|bust|skirt|tail|^ears?$"),
            ("ToeBase", r"toe|ball"), ("Foot", r"foot|ankle"), ("Hand", r"hand|wrist"), ("ForeArm", r"forearm|lowerarm|lowarm|elbow"),
            ("Shoulder", r"shoulder|clavicle|collar"), ("Arm", r"upperarm|uparm|arm"), ("UpLeg", r"upleg|upperleg|thigh|femur"),
            ("Shin", r"shin|calf|lowerleg|lowleg|knee|tibia"), ("Leg", r"leg"), ("Head", r"head"), ("Neck", r"neck"),
            ("Spine", r"spine|chest|torso|abdomen|waist|ribcage"), ("Hips", r"hips|pelvis|hip$")):
        if re.search(pat, n):
            return kind
    return ""


def by_name(names, parents) -> dict:
    out: dict = {}
    legs = {s: any(kind_of(n) == "Shin" and side_of(n) == s for n in names) for s in ("Left", "Right")}
    for i, n in enumerate(names):
        k, s = kind_of(n), side_of(n)
        if k in ("", "skip"):
            continue
        if k in ("Hips", "Neck", "Head", "Spine"):
            if k == "Hips" and s:                      # "hip_l" is the thigh
                out.setdefault(f"{s}UpLeg", i)
            elif k == "Spine":
                out.setdefault("spine", []).append(i)
            elif k == "Neck":
                out.setdefault("necks", []).append(i)
            else:
                out.setdefault(k, i)
            continue
        if not s:
            continue
        if k == "Shin":
            k = "Leg"
        elif k == "Leg" and legs[s]:
            k = "UpLeg"
        out.setdefault(s + k, i)
    if out.get("necks"):
        out["Neck"] = out["necks"][0]
    if "Hips" not in out and "LeftUpLeg" in out and "RightUpLeg" in out:
        out["Hips"] = ancestor(parents, out["LeftUpLeg"], out["RightUpLeg"])
    return out


def up_chain(parents, i):
    out = []
    while i is not None and i >= 0:
        out.append(i)
        i = parents[i]
    return out


def ancestor(parents, a, b):
    bs = set(up_chain(parents, b))
    return next((x for x in up_chain(parents, a) if x in bs), -1)


def by_shape(parents, pos) -> dict:
    """A standing figure, Y up. Legs reach the ground on both sides, arms reach furthest out, the head is on top."""
    pos = facing_front(parents, pos)
    m = shape(parents, pos)
    if m and "LeftToeBase" in m and "RightToeBase" in m:       # toes point forward: does that agree with left and right?
        fwd = sum(pos[m[f"{s}ToeBase"]] - pos[m[f"{s}Foot"]] for s in ("Left", "Right"))
        if fwd[2] < 0 and abs(fwd[2]) > 0.3 * abs(fwd[0]):
            m = {k.replace("Left", "#").replace("Right", "Left").replace("#", "Right"): v for k, v in m.items()}
    return m


def facing_front(parents, pos):
    """Turn the figure about the vertical so that its arms spread along X (it may look along any axis in its file)."""
    q = pos[:, [0, 2]] - np.median(pos[:, [0, 2]], 0)
    val, vec = np.linalg.eigh(q.T @ q)
    if val[1] < 1.6 * max(val[0], 1e-12):
        return pos
    a = vec[:, 1] * (1 if vec[0, 1] >= 0 else -1)
    out = pos.copy()
    out[:, 0], out[:, 2] = pos[:, 0] * a[0] + pos[:, 2] * a[1], -pos[:, 0] * a[1] + pos[:, 2] * a[0]
    return out


def shape(parents, pos) -> dict:
    n = len(parents)
    kids = {i: [j for j in range(n) if parents[j] == i] for i in range(n)}
    leaves = [i for i in range(n) if not kids[i]]
    lo, hi = pos[:, 1].min(), pos[:, 1].max()
    H = max(hi - lo, 1e-9)
    cx = float(np.median(pos[:, 0]))
    xs = pos[:, 0] - cx
    feet = {}
    for sg in (1, -1):
        c = [i for i in leaves if pos[i, 1] < lo + 0.22 * H and xs[i] * sg > 0.01 * H]
        if not c:
            return {}
        feet[sg] = max(c, key=lambda i: (len(up_chain(parents, i)), -pos[i, 1]))
    hips = ancestor(parents, feet[1], feet[-1])
    if hips < 0:
        return {}
    legs = {sg: list(reversed(up_chain(parents, feet[sg])))[len(up_chain(parents, hips)):] for sg in (1, -1)}
    in_legs = set(legs[1]) | set(legs[-1])
    rest = [i for i in leaves if i not in in_legs and pos[i, 1] > pos[hips, 1] - 0.15 * H]
    hands = {}
    for sg in (1, -1):
        c = [i for i in rest if xs[i] * sg > 0.1 * H]
        if not c:
            return {}
        hands[sg] = max(c, key=lambda i: xs[i] * sg)
    chest = ancestor(parents, hands[1], hands[-1])
    if chest < 0:
        return {}
    arms = {sg: list(reversed(up_chain(parents, hands[sg])))[len(up_chain(parents, chest)):] for sg in (1, -1)}
    top = [i for i in rest if i not in arms[1] and i not in arms[-1] and abs(xs[i]) < 0.12 * H]
    head = max(top, key=lambda i: pos[i, 1]) if top else chest
    spine = [i for i in reversed(up_chain(parents, chest)) if i not in up_chain(parents, hips)]
    out = {"Hips": hips, "spine": spine}
    above = [i for i in reversed(up_chain(parents, head)) if i not in up_chain(parents, chest)]
    if len(above) >= 2:
        out["Neck"], out["Head"] = above[0], above[1] if len(above) == 2 else above[-2]
    elif above:
        out["Head"] = above[0]
    for sg in (1, -1):
        s = "Left" if sg > 0 else "Right"
        leg = legs[sg]
        if len(leg) < 2:
            return {}
        ground = pos[leg[-1], 1]
        thigh = leg[0]
        span = pos[thigh, 1] - ground
        ankle = next((i for i in leg[1:] if pos[i, 1] - ground < 0.22 * span), leg[-1])
        between_ = leg[1:leg.index(ankle)] if ankle in leg[1:] else []
        if not between_:
            return {}
        knee = min(between_, key=lambda i: abs(pos[i, 1] - (pos[thigh, 1] + pos[ankle, 1]) / 2))
        out[f"{s}UpLeg"], out[f"{s}Leg"], out[f"{s}Foot"] = thigh, knee, ankle
        after = leg[leg.index(ankle) + 1:]
        if after:
            out[f"{s}ToeBase"] = after[0]
        arm = arms[sg]
        if len(arm) < 2:
            return {}
        fork = next((i for i in arm if len(kids[i]) >= 2 and i != arm[-1]), None)       # the hand carries the fingers
        wrist = fork if fork is not None and arm.index(fork) >= 2 else arm[min(len(arm) - 1, 3 if len(arm) >= 4 else 2 if len(arm) >= 3 else 1)]
        upto = arm[:arm.index(wrist)]
        d = [np.linalg.norm(pos[i] - pos[chest]) for i in arm]
        if len(upto) >= 3:
            start, elbow = upto[1], upto[2] if len(upto) == 3 else min(upto[2:], key=lambda i: abs(np.linalg.norm(pos[i] - pos[upto[1]]) - np.linalg.norm(pos[wrist] - pos[i])))
            out[f"{s}Shoulder"] = upto[0]
        elif len(upto) == 2:
            start, elbow = upto
        else:
            return {}
        del d
        out[f"{s}Arm"], out[f"{s}ForeArm"], out[f"{s}Hand"] = start, elbow, wrist
    return out


def find(names, parents, pos) -> dict:
    """{"Hips": i, "spine": [i, …] from the hips up, "LeftArm": i, …}; {} when this is no two-legged figure."""
    m = by_name(names, parents)
    if not all(k in m for k in MUST):
        m = by_shape(parents, np.asarray(pos, float))
        if not all(k in m for k in MUST):
            return {}
    chain = set(up_chain(parents, m.get("Neck", m.get("Head", m["LeftArm"]))))
    hips_up = set(up_chain(parents, m["Hips"]))
    line = [i for i in reversed(up_chain(parents, m.get("Neck", m.get("Head", m["LeftArm"])))) if i not in hips_up]
    stop = {m.get("Neck"), m.get("Head"), m.get("LeftShoulder"), m["LeftArm"]}
    spine = []
    for i in line:
        if i in stop:
            break
        spine.append(i)
    m["spine"] = spine or [i for i in m.get("spine", []) if i in chain]
    m.pop("necks", None)
    return m


def basis(m: dict, pos: np.ndarray, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Columns: the figure's own left, up and forward, in the space of ``pos``."""
    up = np.asarray(up, float)
    pos = np.asarray(pos, float)
    left = sum(pos[m[f"Left{k}"]] - pos[m[f"Right{k}"]] for k in ("Arm", "UpLeg"))
    left = left - (left @ up) * up
    left /= max(np.linalg.norm(left), 1e-9)
    return np.stack([left, up, np.cross(left, up)], -1)
