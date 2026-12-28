"""Optimise a heavy scan for real-time use: decimate, re-unwrap, bake colour and a normal map, compress.

Environment: cad (trimesh, fast-simplification, xatlas, scipy, Pillow) + DracoPy (top-up).
Inputs: inputs.mesh, or the previous step's output named by params.source_output (e.g. mesh_path).
Outputs: mesh_path (LOD0 .glb), lod_paths, transform (4×4, identity unless the up axis was converted)

The model keeps its coordinates (hotspots and measurements made on the original stay valid) unless
"Convert Z-up to Y-up" is chosen; the transform used is reported so the exhibit packager can follow it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import _bake
import _glb
import _ol

PRESETS = {
    "quest": {"triangles": 150_000, "texture": 2048, "format": "webp", "draco": True,
              "label": "Quest standalone / mobile"},
    "web": {"triangles": 250_000, "texture": 2048, "format": "webp", "draco": True, "label": "Web page"},
    "kiosk": {"triangles": 500_000, "texture": 4096, "format": "jpeg", "draco": False, "label": "Kiosk PC"},
}


def settings(p: dict) -> dict:
    preset = p.get("preset", "web")
    if preset in PRESETS:
        s = dict(PRESETS[preset])
    else:
        s = {"triangles": int(p.get("triangles", 250_000)), "texture": int(p.get("texture_size", 2048)),
             "format": p.get("image_format", "jpeg"), "draco": bool(p.get("draco", False)), "label": "Custom"}
    s["preset"] = preset
    s["normal_map"] = bool(p.get("normal_map", True))
    s["lods"] = max(0, min(2, int(p.get("lods", 2))))
    s["quality"] = max(50, min(100, int(p.get("quality", 88))))
    return s


def load_parts(path: Path):
    """The file's geometries (with their colours), flattened into world space."""
    import trimesh
    scene = trimesh.load(str(path), force="scene")
    _ol.keep_vertex_colors(scene)
    parts = [g for g in scene.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    if not parts:
        _ol.fail(f"{path.name} contains no triangles.")
    return parts


def main() -> None:
    import trimesh
    from scipy.spatial import cKDTree
    spec = _ol.load_spec()
    src = (spec.input_list("model") or spec.input_list("mesh") or [None])[0]
    if src and ((spec.get("input_meta") or {}).get(str(src)) or {}).get("inside"):
        _ol.log("A scene to stand in is made light already; used as it is.")
        _ol.output("mesh_path", str(src))
        _ol.progress(1.0, "Nothing to optimise")
        return
    p = spec.params
    src = None
    if spec.inputs.get("mesh"):
        src = spec.input_list("mesh")[0]
    elif p.get("source_output"):
        val = spec.outputs.get(p["source_output"])
        src = Path(val) if val else None
    if src is None or not src.exists():
        _ol.fail("No mesh to optimise.")
    cfg = settings(p)
    t0 = time.time()
    _ol.progress(0.02, f"Loading {src.name}")
    parts = load_parts(src)
    full_faces = int(sum(len(g.faces) for g in parts))
    T = np.eye(4)
    if p.get("up_axis") == "z_to_y":
        T = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
        for g in parts:
            g.apply_transform(T)
    # dense coloured samples of the original, proportional to area
    areas = np.array([g.area for g in parts])
    n_samples = int(np.clip(2.5 * (cfg["texture"] ** 2), 1_000_000, 8_000_000))
    _ol.progress(0.08, f"Sampling the original surface ({n_samples:,} points)")
    pts, cols, nrms = [], [], []
    for g, a in zip(parts, areas):
        k = max(2000, int(n_samples * a / max(areas.sum(), 1e-12)))
        sp, sc, sn = _bake.surface_samples(g, k, _bake.mesh_colors)
        pts.append(sp)
        cols.append(sc)
        nrms.append(sn)
    pts, cols, nrms = np.concatenate(pts), np.concatenate(cols), np.concatenate(nrms)
    tree = cKDTree(pts)
    geom = trimesh.util.concatenate([trimesh.Trimesh(g.vertices, g.faces, process=False) for g in parts])
    geom.merge_vertices()
    geom.update_faces(geom.nondegenerate_faces())
    geom.remove_unreferenced_vertices()
    od = spec.out_dir("optimised")
    stem = src.stem.replace("_textured", "")
    levels = [0] + list(range(1, cfg["lods"] + 1))
    outputs, report_lods = [], []
    span = 0.85 / len(levels)
    for i in levels:
        base = 0.1 + span * i
        target = max(500, int(cfg["triangles"] / (4 ** i)))
        size = max(256, cfg["texture"] // (2 ** i))
        _ol.progress(base, f"LOD{i}: simplifying {len(geom.faces):,} → {min(target, len(geom.faces)):,} triangles")
        low = _bake.decimate(geom, target)
        low.fix_normals()
        vn = low.vertex_normals.copy()
        _ol.progress(base + span * 0.25, f"LOD{i}: unwrapping")
        V, F, UV, vmap = _bake.unwrap(low)
        N = vn[vmap]
        _ol.progress(base + span * 0.45, f"LOD{i}: baking {size}×{size} colour" + (" + normal map" if cfg["normal_map"] else ""))
        color, normal, cover = _bake.bake(V, F, UV, N, tree, cols, nrms, size, normal_map=cfg["normal_map"])
        name = f"{stem}_{cfg['preset']}.glb" if i == 0 else f"{stem}_{cfg['preset']}_lod{i}.glb"
        out = od / name
        _ol.progress(base + span * 0.85, f"LOD{i}: writing {name}")
        info = _glb.write_glb(out, V, F, normals=N, uvs=UV, base_image=color, normal_image=normal,
                              image_format=cfg["format"], quality=cfg["quality"], draco=cfg["draco"],
                              name=stem, generator="OpenLift Studio scan optimiser",
                              extras={"openlift": {"source": src.name, "lod": i, "preset": cfg["preset"]}})
        outputs.append(out)
        report_lods.append({"lod": i, "file": name, "triangles": int(len(F)), "texture": size, "bytes": info["bytes"],
                            "atlas_coverage": round(cover, 3)})
        _ol.artifact("mesh", out, f"Optimised model, LOD{i} ({len(F):,} triangles, {size}px)" if i else
                     f"Optimised model ({cfg['label']}, {len(F):,} triangles)", up="+Y")
    report = {"source": str(src), "source_triangles": full_faces, "source_bytes": src.stat().st_size,
              "settings": cfg, "lods": report_lods, "transform": T.round(6).tolist(),
              "seconds": round(time.time() - t0, 1)}
    (od / "optimise_report.json").write_text(json.dumps(report, indent=2), "utf-8")
    _ol.artifact("file", od / "optimise_report.json", "Optimisation report")
    _ol.metric("triangles", f"{full_faces:,} → {report_lods[0]['triangles']:,}")
    _ol.metric("size", f"{src.stat().st_size / 1e6:.1f} MB → {report_lods[0]['bytes'] / 1e6:.1f} MB")
    _ol.metric("textures", f"{cfg['texture']}px {cfg['format'].upper()}" + (" + normal map" if cfg["normal_map"] else ""))
    if cfg["draco"]:
        _ol.metric("geometry", "Draco-compressed")
    _ol.output("mesh_path", str(outputs[0]))
    _ol.output("lod_paths", [str(x) for x in outputs])
    _ol.output("transform", T.tolist())
    _ol.progress(1.0, "Optimised")


if __name__ == "__main__":
    main()
