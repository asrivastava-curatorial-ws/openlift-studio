"""Mesh → CAD-ready files: real-world scale, repair, simplification, STL/OBJ and a faceted STEP solid.

Environment: cad (CadQuery/OCP = OpenCascade, trimesh).
Inputs: inputs.mesh, or the previous step's output named by params.source_output (e.g. mesh_path)
Outputs: step_path, stl_path
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import _ol

AXES = {"x": 0, "y": 1, "z": 2}


def load_mesh(path: Path):
    import trimesh
    scene = trimesh.load(str(path), force="scene")
    _ol.keep_vertex_colors(scene)  # glTF COLOR_0 next to a material would be lost when flattening
    m = scene.to_mesh() if hasattr(scene, "to_mesh") else scene.dump(concatenate=True)
    if isinstance(m, trimesh.Trimesh):
        m.process(validate=False)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        _ol.fail(f"{path.name} contains no triangles.")
    return m


def prepare(mesh, p: dict, source: Path):
    import trimesh
    up = p.get("up_axis", "auto")
    if up == "auto":
        up = "y" if source.suffix.lower() in (".glb", ".gltf") else "z"
    if up == "y":  # glTF / three.js convention → CAD convention (Z up)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    if p.get("repair", True):
        mesh.merge_vertices()
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
        trimesh.repair.fix_normals(mesh)
        trimesh.repair.fill_holes(mesh)
    target = float(p.get("target_size_mm") or 0)
    ext = mesh.extents
    if target > 0:
        axis = p.get("size_axis", "max")
        cur = float(ext.max() if axis == "max" else ext[AXES[axis]])
        if cur <= 0:
            _ol.fail("The mesh has zero size along the chosen axis.")
        mesh.apply_scale(target / cur)
    if p.get("center", True):
        lo, hi = mesh.bounds
        mesh.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    return mesh


def write_step_from_stl(stl: Path, step: Path, tolerance: float) -> dict:
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.StlAPI import StlAPI_Reader
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Shape
    from OCP.BRepCheck import BRepCheck_Analyzer

    shape = TopoDS_Shape()
    if not StlAPI_Reader().Read(shape, str(stl)):
        raise RuntimeError("OpenCascade could not read the STL")
    sew = BRepBuilderAPI_Sewing(tolerance)
    sew.Add(shape)
    sew.Perform()
    sewn = sew.SewedShape()
    exp = TopExp_Explorer(sewn, TopAbs_SHELL)
    result, kind = sewn, "surface"
    if exp.More():
        mk = BRepBuilderAPI_MakeSolid()
        n_shells = 0
        while exp.More():
            mk.Add(TopoDS.Shell_s(exp.Current()))
            n_shells += 1
            exp.Next()
        if mk.IsDone():
            solid = mk.Solid()
            if BRepCheck_Analyzer(solid).IsValid():
                result, kind = solid, "solid"
    writer = STEPControl_Writer()
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetCVal_s("write.step.schema", "AP214")
    writer.Transfer(result, STEPControl_AsIs)
    if writer.Write(str(step)) != IFSelect_RetDone:
        raise RuntimeError("STEP writer failed")
    return {"step_kind": kind, "free_edges": sew.NbFreeEdges()}


def face_colors(mesh) -> np.ndarray | None:
    """Per-face sRGB colours (uint8 Nx3) from texture, vertex or face colours; None if uncoloured."""
    import trimesh
    vis = mesh.visual
    try:
        if vis.kind == "texture" and getattr(vis, "uv", None) is not None:
            mat = vis.material
            img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            if img is not None:
                uv = vis.uv[mesh.faces].mean(axis=1)
                return trimesh.visual.color.uv_to_color(uv, img)[:, :3]
        if vis.kind == "face":
            return vis.face_colors[:, :3]
        vc = _ol.mesh_vertex_colors(mesh)  # vertex colours, incl. glTF COLOR_0 next to a material
        if vc is not None:
            return vc[mesh.faces].astype(float).mean(axis=1)[:, :3].astype(np.uint8)
    except Exception as e:  # noqa: BLE001
        _ol.log(f"(no usable colours: {e})")
    return None


def write_colored_step(mesh, colors: np.ndarray, step: Path, tolerance: float) -> dict:
    """Faceted STEP (AP214) with a colour on every face, via OpenCascade's XCAF document."""
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeSolid,
                                    BRepBuilderAPI_Sewing)
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.gp import gp_Pnt
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_AsIs
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool

    V = mesh.vertices
    faces, keep = [], []
    for i, tri in enumerate(mesh.faces):
        a, b, c = (gp_Pnt(*map(float, V[j])) for j in tri)
        poly = BRepBuilderAPI_MakePolygon(a, b, c, True)
        if not poly.IsDone():
            continue
        mf = BRepBuilderAPI_MakeFace(poly.Wire(), True)
        if mf.IsDone():
            faces.append(mf.Face())
            keep.append(i)
    sew = BRepBuilderAPI_Sewing(tolerance)
    for f in faces:
        sew.Add(f)
    sew.Perform()
    result, kind = sew.SewedShape(), "surface"
    exp = TopExp_Explorer(result, TopAbs_SHELL)
    if exp.More():
        mk = BRepBuilderAPI_MakeSolid()
        while exp.More():
            mk.Add(TopoDS.Shell_s(exp.Current()))
            exp.Next()
        if mk.IsDone() and BRepCheck_Analyzer(mk.Solid()).IsValid():
            result, kind = mk.Solid(), "solid"
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    ctool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    main = shapes.AddShape(result, False)
    palette: dict[tuple, object] = {}
    colored = 0
    for f, i in zip(faces, keep):
        sub_shape = sew.Modified(f) if sew.IsModified(f) else f
        lab = shapes.AddSubShape(main, sub_shape)
        if lab.IsNull():
            continue
        key = tuple(int(x) for x in colors[i])
        col = palette.get(key)
        if col is None:
            col = palette[key] = Quantity_Color(key[0] / 255.0, key[1] / 255.0, key[2] / 255.0, Quantity_TOC_sRGB)
        ctool.SetColor(lab, col, XCAFDoc_ColorSurf)
        colored += 1
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetCVal_s("write.step.schema", "AP214")
    w = STEPCAFControl_Writer()
    w.SetColorMode(True)
    w.Transfer(doc, STEPControl_AsIs)
    if w.Write(str(step)) != IFSelect_RetDone:
        raise RuntimeError("STEP writer failed")
    return {"step_kind": kind, "free_edges": sew.NbFreeEdges(), "colored_faces": colored}


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    src = None
    if spec.inputs.get("mesh"):
        src = spec.input_list("mesh")[0]
    elif p.get("source_output"):
        val = spec.outputs.get(p["source_output"])
        src = Path(val) if val else None
    if src is None or not src.exists():
        _ol.fail("No mesh to convert.")
    import trimesh
    _ol.progress(0.05, f"Loading {src.name}")
    mesh = prepare(load_mesh(src), p, src)
    max_faces = int(p.get("faces", 40_000))
    full_faces = len(mesh.faces)
    od = spec.out_dir("cad")
    stem = src.stem.replace("_trellis2", "") or "part"
    stl_full, obj = od / f"{stem}.stl", od / f"{stem}.obj"
    mesh.export(stl_full)
    mesh.export(obj)
    _ol.progress(0.3, "Simplifying for STEP" if full_faces > max_faces else "Preparing STEP")
    step_mesh = mesh
    if full_faces > max_faces:
        try:
            step_mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
        except Exception as e:  # noqa: BLE001
            _ol.warn(f"Simplification failed ({e}); STEP uses the full mesh.")
    tmp_stl = spec.step_dir / "step_input.stl"
    step_mesh.export(tmp_stl)
    step = od / f"{stem}.step"
    _ol.progress(0.45, f"Building STEP from {len(step_mesh.faces):,} facets (OpenCascade sewing)")
    tol = max(1e-4, float(step_mesh.extents.max()) * 1e-6)
    cols = face_colors(mesh) if p.get("colors", True) else None
    info = None
    if cols is not None:
        # transfer colours from the full mesh to the (possibly simplified) STEP facets
        from scipy.spatial import cKDTree
        _, nn = cKDTree(mesh.triangles_center).query(step_mesh.triangles_center)
        try:
            info = write_colored_step(step_mesh, cols[nn], step, tol)
        except Exception as e:  # noqa: BLE001
            _ol.warn(f"Coloured STEP failed ({e}); writing an uncoloured STEP instead.")
    if info is None:
        info = write_step_from_stl(tmp_stl, step, tol)
    report = {
        "source": str(src), "units": "mm" if float(p.get("target_size_mm") or 0) > 0 else "model units",
        "size": [round(float(x), 3) for x in mesh.extents], "triangles_full": int(full_faces),
        "triangles_step": int(len(step_mesh.faces)), "watertight": bool(mesh.is_watertight),
        "volume": round(float(mesh.volume), 3) if mesh.is_watertight else None, **info,
    }
    rep = od / f"{stem}_report.json"
    rep.write_text(json.dumps(report, indent=1))
    for k in ("size", "watertight", "step_kind", "triangles_step"):
        _ol.metric(k, report[k])
    if not mesh.is_watertight:
        _ol.warn("The mesh is not watertight, so the STEP is an open surface rather than a solid. "
                 "Most CAD tools can still import and measure it.")
    coloured = " with colours" if report.get("colored_faces") else ""
    _ol.artifact("cad", step, f"STEP ({report['step_kind']}{coloured}, {len(step_mesh.faces):,} facets)")
    _ol.artifact("mesh", stl_full, "STL (full resolution)", up="+Z")
    _ol.artifact("file", obj, "OBJ")
    _ol.artifact("file", rep, "CAD report")
    _ol.output("step_path", str(step))
    _ol.output("stl_path", str(stl_full))
    _ol.progress(1.0, f"CAD files written ({' × '.join(f'{x:.1f}' for x in mesh.extents)} {report['units']})")


if __name__ == "__main__":
    main()
