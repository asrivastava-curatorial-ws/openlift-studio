"""Put body motions (BVH) on a rigged character, or on a plain mannequin, and write an animated GLB (and FBX).

Environment: blender (bpy). Inputs: character (GLB, FBX, VRM with a skeleton; optional), motion (BVH files), or
outputs.motion_paths / outputs.rigged_path of earlier steps. Params: in_place, fbx, loop.
Outputs: glb_path, mesh_path, fbx_path
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

import _bvh as b
import _ol
import _retarget


def mannequin(bpy, sk: b.Skeleton):
    """A simple figure of smooth capsules on the standard skeleton: Z up, facing −Y, 1 unit = 1 m."""
    from mathutils import Vector
    pos, _ = b.fk(sk, np.array([[0.0, 0, 0]]), np.tile(np.eye(3), (1, len(sk.names), 1, 1)))
    P = pos[0] / 100.0
    P[:, 1] -= P[:, 1].min() - 0.03
    Q = np.stack([P[:, 0], -P[:, 2], P[:, 1]], -1)
    arm = bpy.data.objects.new("Mannequin", bpy.data.armatures.new("Mannequin"))
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    kids = {i: [j for j, p in enumerate(sk.parents) if p == i] for i in range(len(sk.names))}
    follow = {"Hips": "Spine", "Spine2": "Neck", "LeftHand": None, "RightHand": None}
    tails = []
    for j, n in enumerate(sk.names):
        e = arm.data.edit_bones.new(n)
        e.head = Vector(Q[j])
        nxt = follow.get(n, sk.names[kids[j][0]] if kids[j] else None)
        t = Q[sk.index[nxt]] if nxt else Q[j] + np.array([sk.ends[n][0], -sk.ends[n][2], sk.ends[n][1]]) / 100.0
        e.tail = Vector(t)
        tails.append(np.asarray(t))
        if sk.parents[j] >= 0:
            e.parent = arm.data.edit_bones[sk.names[sk.parents[j]]]
    bpy.ops.object.mode_set(mode="OBJECT")
    R = {"Hips": (0.115, 0.115), "Spine": (0.105, 0.11), "Spine1": (0.115, 0.125), "Spine2": (0.13, 0.075), "Neck": (0.05, 0.05), "Head": (0.092, 0.092),
         "Shoulder": (0.055, 0.055), "Arm": (0.05, 0.04), "ForeArm": (0.041, 0.031), "Hand": (0.04, 0.028),
         "UpLeg": (0.078, 0.056), "Leg": (0.055, 0.038), "Foot": (0.042, 0.038), "ToeBase": (0.038, 0.034)}
    V, F, W = [], [], []
    seg, rings = 20, 6
    for j, n in enumerate(sk.names):
        r0, r1 = R[n.replace("Left", "").replace("Right", "")]
        a, c = Q[j].copy(), tails[j].copy()
        if n == "Head":
            a, c = a + [0, 0, 0.085], a + [0, 0, 0.13]
        if n == "Foot":
            a = a - [0, 0, 0.02]
        d = c - a
        ln = np.linalg.norm(d)
        z = d / max(ln, 1e-6)
        x = np.cross(z, [0, 1.0, 0] if abs(z[1]) < 0.9 else [1.0, 0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        start = len(V)
        prof = [(-r0 * np.cos(t), r0 * np.sin(t)) for t in np.linspace(0.08, np.pi / 2, rings)] + \
               [(ln + r1 * np.sin(t), r1 * np.cos(t)) for t in np.linspace(0, np.pi / 2 - 0.08, rings)]
        wide = {"Spine2": 1.25, "Spine1": 1.2, "Spine": 1.15, "Hips": 1.25}.get(n, 1.0)
        for h_, r in prof:
            for k in range(seg):
                t = 2 * np.pi * k / seg
                off = x * np.cos(t) * r + y * np.sin(t) * r
                off[0] *= wide
                off[1] *= 0.82 if wide > 1 else 1.0
                V.append(a + z * h_ + off)
                W.append(j)
        m = len(prof)
        for i in range(m - 1):
            for k in range(seg):
                p, q = start + i * seg + k, start + i * seg + (k + 1) % seg
                F.append((p, q, q + seg, p + seg))
        F.append(tuple(start + k for k in reversed(range(seg))))
        F.append(tuple(start + (m - 1) * seg + k for k in range(seg)))
    me = bpy.data.meshes.new("Mannequin")
    me.from_pydata([tuple(v) for v in V], [], F)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    ob = bpy.data.objects.new("Mannequin mesh", me)
    bpy.context.scene.collection.objects.link(ob)
    W = np.asarray(W)
    for j, n in enumerate(sk.names):
        ob.vertex_groups.new(name=n).add(np.nonzero(W == j)[0].tolist(), 1.0, "REPLACE")
    mat = bpy.data.materials.new("Clay")
    mat.use_nodes = True
    bs = next(x for x in mat.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
    bs.inputs["Base Color"].default_value = (0.62, 0.66, 0.72, 1)
    bs.inputs["Roughness"].default_value = 0.6
    me.materials.append(mat)
    ob.parent = arm
    mod = ob.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    return arm


def load_character(bpy, path: Path):
    ext = path.suffix.lower()
    if ext == ".vrm":                                   # a VRM is a glTF file with a different name
        import shutil
        import tempfile
        tmp = Path(tempfile.mkdtemp()) / (path.stem + ".glb")
        shutil.copyfile(path, tmp)
        path, ext = tmp, ".glb"
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path), use_anim=False)
    else:
        _ol.fail(f"{path.name}: use a character with a skeleton as GLB, FBX or VRM (Characters → Auto-rig adds one).")
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if not arms:
        _ol.fail(f"{path.name} has no skeleton. Add one first with Characters → Auto-rig, or tick ‘Add a skeleton first’.")
    arm = max(arms, key=lambda o: len(o.data.bones))
    for o in bpy.context.scene.objects:                 # drop what it was doing before
        if o.animation_data:
            o.animation_data_clear()
    for a in list(bpy.data.actions):
        bpy.data.actions.remove(a)
    for pb in arm.pose.bones:
        pb.location, pb.rotation_quaternion, pb.scale = (0, 0, 0), (1, 0, 0, 0), (1, 1, 1)
    return arm


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    files = [Path(x) for x in spec.input_list("motion")] or [Path(x) for x in spec.outputs.get("motion_paths") or []]
    if not files:
        _ol.fail("Add a motion (BVH file) first.")
    given = spec.input_list("character")
    char = Path(spec.outputs["rigged_path"]) if spec.outputs.get("rigged_path") else given[0] if given else None
    import bpy
    _ol.log(f"Blender {bpy.app.version_string}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    _ol.progress(0.05, "Loading the character")
    arm = load_character(bpy, char) if char else mannequin(bpy, b.Skeleton.human())
    bones = list(arm.data.bones)
    names = [x.name for x in bones]
    parents = [names.index(x.parent.name) if x.parent else -1 for x in bones]
    rest = np.array([np.array(x.matrix_local) for x in bones])
    up = np.array(arm.matrix_world.inverted().to_3x3() @ __import__("mathutils").Vector((0, 0, 1)))
    up = up / np.linalg.norm(up)
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    arm.animation_data_create()
    longest, used, fps0 = 0, {}, None
    for i, f in enumerate(files):
        _ol.progress(0.15 + 0.6 * i / len(files), f"Moving {f.stem} onto the character")
        try:
            sk, root, local, fps = b.read(f)
        except (OSError, ValueError, IndexError, StopIteration) as e:
            _ol.fail(f"{f.name} could not be read as a BVH motion ({e}).")
        fps0 = fps0 or fps
        if abs(fps - fps0) > 0.01:                      # one clock for all: resample to the first motion's rate
            n = max(2, round(len(root) * fps0 / fps))
            t = np.linspace(0, len(root) - 1, n)
            a0 = np.floor(t).astype(int)
            a1, x = np.minimum(a0 + 1, len(root) - 1), (t - np.floor(t))
            q = b.quat(local)
            local = b.matrix(q[a0] * (1 - x)[:, None, None] + q[a1] * x[:, None, None])
            sk.moves = {j: v[a0] * (1 - x)[:, None] + v[a1] * x[:, None] for j, v in sk.moves.items()}
            root = root[a0] * (1 - x)[:, None] + root[a1] * x[:, None]
        try:
            r = _retarget.retarget(sk, root, local, names, parents, rest, up, bool(p.get("in_place")))
        except ValueError as e:
            _ol.fail(f"{f.name}: {e}" if str(e) != "no figure" else
                     f"{(char or f).name}: no two-legged figure with arms was recognised in its skeleton, so a body motion does not fit it.")
        used = r["map"]
        title = _ol.file_name(f.stem, "motion")
        act = bpy.data.actions.new(title)
        T = len(root)
        frames = np.arange(T, dtype=np.float64)

        def curve(path: str, k: int, values: np.ndarray, group: str, act=act, frames=frames) -> None:
            fc = act.fcurves.new(data_path=path, index=k, action_group=group)
            fc.keyframe_points.add(len(values))
            fc.keyframe_points.foreach_set("co", np.stack([frames, values], -1).ravel())
            fc.keyframe_points.foreach_set("interpolation", [1] * len(values))       # linear
            fc.update()
        moving = {v for k, v in used.items() if k != "spine"} | set(used["spine"])
        for j in sorted(moving):
            for k in range(4):
                curve(f'pose.bones["{names[j]}"].rotation_quaternion', k, r["quats"][:, j, k], names[j])
        for k in range(3):
            curve(f'pose.bones["{names[r["hips"]]}"].location', k, r["move"][:, k], names[r["hips"]])
        tr = arm.animation_data.nla_tracks.new()
        tr.name = title
        st = tr.strips.new(title, 0, act)
        st.name = title
        if i:
            tr.mute = True
        longest = max(longest, T)
    whole = int(round(fps0))
    sc.render.fps, sc.render.fps_base = whole, whole / fps0
    sc.frame_start, sc.frame_end = 0, longest - 1
    _ol.log("Bones used: " + ", ".join(f"{k} = {names[v]}" for k, v in used.items() if k != "spine"))
    od = spec.out_dir("animated")
    stem = _ol.file_name((given[0].stem if given else "mannequin").replace("_rigged", ""), "character")
    out, n = od / f"{stem}-{_ol.file_name(files[0].stem, 'motion')}.glb", 2
    while out.exists():
        out, n = od / f"{stem}-{_ol.file_name(files[0].stem, 'motion')}-{n}.glb", n + 1
    _ol.progress(0.8, "Writing the animated model")
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB", use_selection=False, export_animations=True,
                              export_animation_mode="NLA_TRACKS", export_force_sampling=True, export_optimize_animation_size=True,
                              export_skins=True, export_apply=False, export_cameras=False, export_lights=False)
    _ol.artifact("mesh", out, f"{stem} · {len(files)} motion(s) · {longest / fps0:.1f} s", animated=True, rigged=True)
    _ol.output("glb_path", str(out))
    _ol.output("mesh_path", str(out))
    if p.get("fbx"):
        fbx = out.with_suffix(".fbx")
        for tr in arm.animation_data.nla_tracks:
            tr.mute = False
        bpy.ops.export_scene.fbx(filepath=str(fbx), use_selection=False, object_types={"MESH", "ARMATURE", "EMPTY"},
                                 apply_scale_options="FBX_SCALE_ALL", axis_forward="-Z", axis_up="Y", add_leaf_bones=False,
                                 path_mode="COPY", embed_textures=True, bake_anim=True, bake_anim_use_nla_strips=True,
                                 bake_anim_use_all_actions=False)
        _ol.artifact("file", fbx, "FBX with the animation, for Unity, Unreal and Maya")
        _ol.output("fbx_path", str(fbx))
    _ol.metric("motions", len(files))
    _ol.metric("length", f"{longest / fps0:.1f} s")
    _ol.metric("bones_moved", len({v for k, v in used.items() if k != 'spine'} | set(used["spine"])))
    _ol.progress(1.0, "Animated")


if __name__ == "__main__":
    main()
    # bpy can crash while Python shuts down; every file is written by now
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
