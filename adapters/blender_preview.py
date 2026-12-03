"""Viewer preview of USD / USDZ / Blender / Collada / Alembic files → .glb, run in the Blender env (bpy).

Spec (JSON file, argv[1]): {"input": "...", "output": "....glb", "info": "....json"}
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import _ol

BLENDER_EXT = {".usdz", ".usd", ".usda", ".usdc", ".blend", ".dae", ".abc"}


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    src, out, info_path = Path(spec["input"]), Path(spec["output"]), Path(spec["info"])
    ext = src.suffix.lower()
    if ext not in BLENDER_EXT:
        _ol.fail(f"{ext} is not a format this preview understands")
    if not src.is_file():
        _ol.fail(f"{src} does not exist")
    _ol.progress(0.1, f"Opening {src.name} in Blender")
    import bpy

    try:
        if ext == ".blend":
            bpy.ops.wm.open_mainfile(filepath=str(src), load_ui=False)
        else:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            if ext in (".usdz", ".usd", ".usda", ".usdc"):
                bpy.ops.wm.usd_import(filepath=str(src))
            elif ext == ".dae":
                bpy.ops.wm.collada_import(filepath=str(src))
            else:
                bpy.ops.wm.alembic_import(filepath=str(src), as_background_job=False)
    except Exception as e:  # noqa: BLE001
        _ol.fail(f"Blender could not open {src.name}: {e}")
    meshes = [o for o in bpy.context.scene.objects if o.type in ("MESH", "CURVE", "SURFACE", "META", "FONT")]
    if not meshes:
        _ol.fail(f"{src.name} contains no mesh objects to show")
    _ol.progress(0.6, "Writing the preview mesh")
    tmp = out.with_name(out.stem + ".partial.glb")
    try:
        bpy.ops.export_scene.gltf(filepath=str(tmp), export_format="GLB", use_selection=False,
                                  export_apply=True, export_animations=False, export_cameras=False,
                                  export_lights=False)
    except TypeError:  # options differ between Blender versions
        bpy.ops.export_scene.gltf(filepath=str(tmp), export_format="GLB")
    if not tmp.is_file() or tmp.stat().st_size == 0:
        _ol.fail("the preview mesh is empty")
    tmp.replace(out)
    tris = 0
    for o in meshes:
        if o.type == "MESH":
            tris += sum(max(len(p.vertices) - 2, 0) for p in o.data.polygons)
    info_path.write_text(json.dumps({"source": src.name, "format": ext[1:].upper(), "objects": len(meshes),
                                     "triangles": tris, "up": "+Y"}), "utf-8")
    _ol.progress(1.0, "Preview ready")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # bpy can crash while the interpreter shuts down; the work is done and saved


if __name__ == "__main__":
    main()
