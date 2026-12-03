"""Mesh → game-ready asset package for Godot, Unity and Unreal.

Environment: cad (trimesh, xatlas, CoACD, fast-simplification).
* real-world scale (metres), Y-up, pivot at the base centre
* LODs by quadric decimation; textures re-baked per LOD (UV unwrap with xatlas, colour transfer
  from the source surface) so vertex-coloured meshes (splat meshes, TripoSG) get a texture too.
  A textured LOD0 that already fits the budget keeps its original PBR material untouched.
* collision: single convex hull or CoACD convex decomposition, named for each engine's import rules
  (Godot ``-convcolonly`` hints, Unreal ``UCX_`` prefix, separate collider file for Unity)
Outputs: game_dir, glb_path
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

import _ol

AXES = {"x": 0, "y": 1, "z": 2}


def safe_name(stem: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_")
    for suffix in ("_trellis2", "_triposg", "_textured", "_rigged", "_triposplat"):
        s = s.replace(suffix, "")
    return (s or "Asset")[:48]


def load_scene(path: Path, up: str):
    import trimesh
    scene = trimesh.load(str(path), force="scene")
    _ol.keep_vertex_colors(scene)  # glTF COLOR_0 next to a material would be lost by scene.dump()
    if up == "auto":
        up = "y" if path.suffix.lower() in (".glb", ".gltf", ".obj") else "z"
    if up == "z":  # convert Z-up sources to glTF's Y-up
        scene.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    return scene


def texture_image(mesh):
    """The base-colour texture of a UV-mapped mesh, or None (untextured, or colours per vertex)."""
    vis = mesh.visual
    if vis.kind != "texture" or getattr(vis, "uv", None) is None:
        return None
    mat = getattr(vis, "material", None)
    return getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)


def color_samples(scene, n: int = 1_500_000):
    """Dense coloured surface samples from every geometry (texture, vertex colours or material colour)."""
    import trimesh
    pts, cols = [], []
    meshes = [g for g in scene.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    areas = np.array([m.area for m in meshes])
    for m, a in zip(meshes, areas):
        k = max(1000, int(n * a / max(areas.sum(), 1e-12)))
        p, fi = trimesh.sample.sample_surface(m, k, seed=0)
        c = np.full((len(p), 4), 200, np.uint8)
        vis = m.visual
        try:
            tri = m.triangles[fi]
            bary = trimesh.triangles.points_to_barycentric(tri, p)
            mat = getattr(vis, "material", None)
            img = texture_image(m)
            vc = None if img is not None else _ol.mesh_vertex_colors(m)
            if img is not None:
                uv = np.einsum("ij,ijk->ik", bary, vis.uv[m.faces[fi]])
                c = trimesh.visual.color.uv_to_color(uv, img)
            elif vc is not None:
                c = np.einsum("ij,ijk->ik", bary, vc[m.faces[fi]].astype(float)).clip(0, 255).astype(np.uint8)
            elif mat is not None:
                base = getattr(mat, "baseColorFactor", None)
                if base is None:
                    base = getattr(mat, "main_color", None)
                if base is not None:
                    c[:] = np.asarray(base, dtype=np.uint8)
            factor = getattr(mat, "baseColorFactor", None) if (img is not None or vc is not None) else None
            if factor is not None:
                c = (c.astype(float) * np.asarray(factor, float).reshape(1, 4) / 255.0).clip(0, 255).astype(np.uint8)
        except Exception as e:  # noqa: BLE001
            _ol.log(f"(colour sampling fallback: {e})")
        pts.append(p)
        cols.append(c)
    return np.concatenate(pts), np.concatenate(cols)


def bake_texture(mesh, tree, colors, size: int):
    """UV-unwrap ``mesh`` with xatlas and bake colours from the nearest source samples."""
    import trimesh
    import xatlas
    from PIL import Image
    from scipy import ndimage
    vmap, idx, uv = xatlas.parametrize(mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32))
    verts = mesh.vertices[vmap]
    tex = np.zeros((size, size, 4), np.uint8)
    filled = np.zeros((size, size), bool)
    puv = uv * (size - 1)
    for f in idx:
        a, b, c = puv[f]
        lo = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
        hi = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
        lo = np.clip(lo, 0, size - 1)
        hi = np.clip(hi, 0, size - 1)
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        q = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], 1)
        v0, v1 = b - a, c - a
        d = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(d) < 1e-12:
            continue
        w1 = ((q[:, 0] - a[0]) * v1[1] - v1[0] * (q[:, 1] - a[1])) / d
        w2 = (v0[0] * (q[:, 1] - a[1]) - (q[:, 0] - a[0]) * v0[1]) / d
        w0 = 1 - w1 - w2
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not inside.any():
            continue
        P = (w0[inside, None] * verts[f[0]] + w1[inside, None] * verts[f[1]] + w2[inside, None] * verts[f[2]])
        _, nn = tree.query(P)
        px = (q[inside] - 0.5).astype(int)
        tex[size - 1 - px[:, 1], px[:, 0]] = colors[nn]
        filled[size - 1 - px[:, 1], px[:, 0]] = True
    # pad charts so mip-mapping never shows black seams
    _, (iy, ix) = ndimage.distance_transform_edt(~filled, return_indices=True)
    tex = tex[iy, ix]
    tex[..., 3] = 255
    img = Image.fromarray(tex, "RGBA").convert("RGB")
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=img, metallicFactor=0.0, roughnessFactor=0.8,
                                                   doubleSided=False)
    out = trimesh.Trimesh(verts, idx, visual=trimesh.visual.TextureVisuals(uv=uv, material=material), process=False)
    return out, img


def decimate(mesh, faces: int):
    if len(mesh.faces) <= faces:
        return mesh.copy()
    try:
        return mesh.simplify_quadric_decimation(face_count=faces)
    except Exception as e:  # noqa: BLE001
        _ol.warn(f"Decimation failed ({e}); using the full mesh.")
        return mesh.copy()


def collision_hulls(mesh, mode: str, max_hulls: int):
    import trimesh
    if mode == "none":
        return []
    base = decimate(mesh, 8000)
    if mode == "convex":
        return [base.convex_hull]
    import coacd
    parts = coacd.run_coacd(coacd.Mesh(base.vertices, base.faces), threshold=0.08, max_convex_hull=max_hulls,
                            preprocess_resolution=40, mcts_iterations=80)
    return [trimesh.Trimesh(v, f).convex_hull for v, f in parts]


def is_rigged(path: Path) -> bool:
    """True for glTF binaries that contain skins (skeletons); those are passed through untouched."""
    if path.suffix.lower() != ".glb":
        return False
    import struct
    with open(path, "rb") as f:
        head = f.read(20)
        if len(head) < 20 or head[:4] != b"glTF":
            return False
        length, ctype = struct.unpack("<II", head[12:20])
        if ctype != 0x4E4F534A:  # "JSON"
            return False
        doc = json.loads(f.read(length))
    return bool(doc.get("skins"))


def export_rigged(spec, src: Path, name: str, merged, engine: str, p: dict) -> None:
    import shutil
    import trimesh
    od = spec.out_dir("game") / name
    od.mkdir(parents=True, exist_ok=True)
    glb = od / f"{name}.glb"
    shutil.copyfile(src, glb)
    hulls = collision_hulls(merged, p.get("collision", "convex"), int(p.get("max_hulls", 12)))
    if hulls:
        col = trimesh.Scene()
        for i, h in enumerate(hulls):
            col.add_geometry(h, node_name=f"{name}_Collider{i}", geom_name=f"{name}_Collider{i}")
        col.export(od / f"{name}_colliders.glb")
    (od / "README.txt").write_text(
        f"{name}.glb is the rigged model (skeleton + skin weights) exactly as produced, ready for "
        f"{engine.title()}'s glTF importer. Scale/pivot were left untouched to keep the rig intact; "
        f"{name}_colliders.glb holds rest-pose collision hulls.\n")
    _ol.warn("Rigged model copied unchanged (no LOD/scale changes) so the skeleton stays intact.")
    _ol.artifact("mesh", glb, "Rigged game asset (GLB)", up="+Y", rigged=True)
    _ol.artifact("folder", od, f"{engine.title()} package folder")
    _ol.output("game_dir", str(od))
    _ol.output("glb_path", str(glb))
    _ol.output("asset_name", name)
    _ol.progress(1.0, "Rigged package ready")


def main() -> None:
    import trimesh
    spec = _ol.load_spec()
    p = spec.params
    src = None
    if spec.inputs.get("mesh"):
        src = spec.input_list("mesh")[0]
    else:
        for key in ("rigged_path", "mesh_path"):
            if spec.outputs.get(key):
                src = Path(spec.outputs[key])
                break
    if src is None or not src.exists():
        _ol.fail("No mesh to export.")
    engine = p.get("engine", "godot")
    name = safe_name(src.stem)
    _ol.progress(0.03, f"Loading {src.name}")
    scene = load_scene(src, p.get("up_axis", "auto"))
    geoms = [g for g in scene.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    if not geoms:
        _ol.fail(f"{src.name} has no triangles.")
    merged = trimesh.util.concatenate(geoms)
    if is_rigged(src):
        export_rigged(spec, src, name, merged, engine, p)
        return
    # ---- scale to metres and set the pivot at the base centre
    scale = 1.0
    target = float(p.get("real_size_m") or 0)
    if target > 0:
        axis = p.get("size_axis", "max")
        ext = merged.extents
        cur = float(ext.max() if axis == "max" else ext[AXES[axis]])
        scale = target / cur if cur > 0 else 1.0
    lo, hi = merged.bounds * scale
    origin = p.get("origin", "base")
    if origin == "base":
        offset = np.array([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
    elif origin == "center":
        offset = -(lo + hi) / 2
    else:
        offset = np.zeros(3)
    T = np.eye(4)
    T[:3, :3] *= scale
    T[:3, 3] = offset
    for g in geoms:
        g.apply_transform(T)
    merged.apply_transform(T)

    od = spec.out_dir("game") / name
    od.mkdir(parents=True, exist_ok=True)
    (od / "textures").mkdir(exist_ok=True)
    budget = int(p.get("max_triangles", 60_000))
    n_lods = 0 if engine in ("godot", "unreal") else int(p.get("lods", 2))
    tex_size = int(p.get("texture_size", 2048))
    single_textured = (len(geoms) == 1 and texture_image(geoms[0]) is not None and len(geoms[0].faces) <= budget)
    _ol.progress(0.1, "Sampling surface colours")
    pts, cols = color_samples(trimesh.Scene(geoms))
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    lods = []
    for level in range(n_lods + 1):
        faces = int(budget * (0.35 ** level))
        size = max(256, tex_size >> level)
        if level == 0 and single_textured:
            lods.append((geoms[0].copy(), None))
            _ol.log("LOD0 keeps the original PBR material")
            continue
        _ol.progress(0.15 + 0.5 * level / (n_lods + 1), f"LOD{level}: {faces:,} triangles, {size}px texture")
        dec = decimate(merged, faces)
        baked, img = bake_texture(dec, tree, cols, size)
        img.save(od / "textures" / f"{name}_LOD{level}_basecolor.png")
        lods.append((baked, img))
    _ol.progress(0.7, "Building collision")
    hulls = collision_hulls(merged, p.get("collision", "convex"), int(p.get("max_hulls", 12)))

    out_scene = trimesh.Scene()
    if engine == "godot":
        out_scene.add_geometry(lods[0][0], node_name=name, geom_name=name)
        for i, h in enumerate(hulls):  # Godot import hint: convex collision only
            out_scene.add_geometry(h, node_name=f"{name}_hull{i}-convcolonly", geom_name=f"{name}_hull{i}")
    elif engine == "unreal":
        out_scene.add_geometry(lods[0][0], node_name=name, geom_name=name)
        for i, h in enumerate(hulls):  # Unreal: UCX_<mesh>_NN convex collision
            out_scene.add_geometry(h, node_name=f"UCX_{name}_{i:02d}", geom_name=f"UCX_{name}_{i:02d}")
    else:  # unity / generic: LOD meshes, colliders in a separate file
        for level, (m, _) in enumerate(lods):
            out_scene.add_geometry(m, node_name=f"{name}_LOD{level}", geom_name=f"{name}_LOD{level}")
        if hulls:
            col = trimesh.Scene()
            for i, h in enumerate(hulls):
                col.add_geometry(h, node_name=f"{name}_Collider{i}", geom_name=f"{name}_Collider{i}")
            col.export(od / f"{name}_colliders.glb")
    glb = od / f"{name}.glb"
    out_scene.export(glb)
    lods[0][0].export(od / f"{name}.obj")
    info = {
        "name": name, "engine": engine, "source": str(src), "units": "metres" if target > 0 else "source units",
        "size": [round(float(x), 4) for x in (merged.extents)], "up": "+Y (glTF)", "pivot": origin,
        "lods": [{"level": i, "triangles": int(len(m.faces))} for i, (m, _) in enumerate(lods)],
        "collision_hulls": len(hulls), "texture_size": tex_size,
    }
    (od / "asset.json").write_text(json.dumps(info, indent=1))
    readme = {
        "godot": f"Godot 4: copy this folder into your project (res://). {name}.glb imports as a scene; the "
                 f"‘-convcolonly’ nodes become a StaticBody3D with convex CollisionShape3D. Godot generates mesh LODs "
                 "automatically on import (Import dock → Meshes → Generate LODs).",
        "unity": f"Unity: either install glTFast (Package Manager → com.unity.cloud.gltfast) and drop {name}.glb into "
                 f"Assets, or use {name}.fbx (if exported): meshes named _LOD0/_LOD1/... become a LOD Group. "
                 f"Add MeshColliders (convex) from {name}_colliders.glb.",
        "unreal": f"Unreal Engine 5: import {name}.fbx (if exported) — UCX_ meshes become convex collision. "
                  f"{name}.glb also imports via Interchange; enable Nanite or auto-LOD in the Static Mesh editor.",
        "generic": f"{name}.glb (glTF 2.0, Y-up, metres when a size was given), {name}.obj for other tools, "
                   f"{name}_colliders.glb for physics.",
    }[engine]
    (od / "README.txt").write_text(readme + "\n\nGenerated by OpenLift Studio.\n")
    _ol.metric("lod0_triangles", int(len(lods[0][0].faces)))
    _ol.metric("collision_hulls", len(hulls))
    _ol.metric("size", info["size"])
    _ol.artifact("mesh", glb, f"Game asset for {engine.title()} ({len(lods)} LOD, {len(hulls)} hulls)", up="+Y")
    _ol.artifact("folder", od, f"{engine.title()} package folder")
    _ol.output("game_dir", str(od))
    _ol.output("glb_path", str(glb))
    _ol.output("asset_name", name)
    _ol.progress(1.0, f"{engine.title()} package ready")


if __name__ == "__main__":
    main()
