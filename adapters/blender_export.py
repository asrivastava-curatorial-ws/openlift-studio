"""Convert a game-ready GLB into FBX (Unity / Unreal / Maya) and USDZ (Apple AR) with Blender's bpy.

Environment: blender (bpy 4.2 LTS as a Python module, GPL-3.0). Uses Blender's own glTF importer
and FBX / USD exporters. Node names from the GLB (…_LOD0, UCX_…) are kept, so Unity builds LOD
Groups and Unreal builds convex collision on import.
Outputs: fbx_path, usdz_path
"""

from __future__ import annotations

from pathlib import Path

import _ol


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    glb = Path(spec.outputs.get("glb_path") or spec.outputs.get("rigged_path") or "")
    if not glb.exists():
        _ol.fail("No GLB to convert.")
    import bpy
    _ol.log(f"Blender {bpy.app.version_string}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _ol.progress(0.1, f"Importing {glb.name}")
    bpy.ops.import_scene.gltf(filepath=str(glb))
    out_dir = glb.parent
    fbx = out_dir / (glb.stem + ".fbx")
    engine = p.get("engine", "unity")
    _ol.progress(0.4, "Writing FBX")
    bpy.ops.export_scene.fbx(
        filepath=str(fbx), use_selection=False, object_types={"MESH", "ARMATURE", "EMPTY"},
        apply_scale_options="FBX_SCALE_ALL", axis_forward="-Z", axis_up="Y", use_mesh_modifiers=True,
        mesh_smooth_type="FACE", add_leaf_bones=False, path_mode="COPY", embed_textures=True,
        bake_anim=True, use_custom_props=False)
    _ol.artifact("file", fbx, f"FBX for {engine.title()} (textures embedded)")
    outputs = {"fbx_path": str(fbx)}
    if p.get("usdz", False):
        _ol.progress(0.7, "Writing USDZ")
        usdz = out_dir / (glb.stem + ".usdz")
        bpy.ops.wm.usd_export(filepath=str(usdz), export_textures=True, export_materials=True)
        _ol.artifact("file", usdz, "USDZ (Apple AR Quick Look)")
        outputs["usdz_path"] = str(usdz)
    for k, v in outputs.items():
        _ol.output(k, v)
    _ol.progress(1.0, "Engine formats written")


if __name__ == "__main__":
    import os
    import sys
    main()
    # bpy (Blender as a module) can crash while tearing down at interpreter exit; all files are
    # written and flushed by now, so leave immediately with success.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
