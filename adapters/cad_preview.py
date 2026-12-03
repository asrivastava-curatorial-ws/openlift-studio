"""Viewer preview of a CAD file: STEP / IGES / BREP → binary glTF (.glb), run in the CAD tool's env.

Reads the file with OpenCascade's XDE readers (keeps names, assembly structure and colours),
tessellates it with a tolerance relative to the model size and writes a glb in glTF's units and axes
(metres, +Y up). If the XDE path fails, the shapes are tessellated with CadQuery and written with
trimesh (geometry only, no colours).

Spec (JSON file, argv[1]): {"input": "...", "output": "....glb", "info": "....json"}
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import _ol

CAD_EXT = {".step", ".stp", ".iges", ".igs", ".brep", ".brp"}


def _bbox_mm(shape) -> tuple[float, float, float]:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        return (0.0, 0.0, 0.0)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return (x1 - x0, y1 - y0, z1 - z0)


def _read_document(path: Path):
    """XDE document with the file's shapes, names and colours."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    XCAFApp_Application.GetApplication_s().InitDocument(doc)
    ext = path.suffix.lower()
    if ext in (".iges", ".igs"):
        try:
            from OCP.IGESCAFControl import IGESCAFControl_Reader  # noqa: F401 - not in every OCP build
        except ImportError:
            from OCP.IGESControl import IGESControl_Reader

            plain = IGESControl_Reader()
            if plain.ReadFile(str(path)) != IFSelect_RetDone:
                raise RuntimeError(f"OpenCascade could not read {path.name} (not a valid IGES file?)")
            plain.TransferRoots()
            XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()).AddShape(plain.OneShape())
            return doc
    if ext in (".step", ".stp", ".iges", ".igs"):
        if ext in (".step", ".stp"):
            from OCP.STEPCAFControl import STEPCAFControl_Reader as Reader
        else:
            from OCP.IGESCAFControl import IGESCAFControl_Reader as Reader
        reader = Reader()
        reader.SetColorMode(True)
        reader.SetNameMode(True)
        if hasattr(reader, "SetLayerMode"):
            reader.SetLayerMode(True)
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            raise RuntimeError(f"OpenCascade could not read {path.name} (not a valid {ext[1:].upper()} file?)")
        if not reader.Transfer(doc):
            raise RuntimeError(f"OpenCascade read {path.name} but could not convert its shapes")
    else:  # BREP: geometry only
        from OCP.BRep import BRep_Builder
        from OCP.BRepTools import BRepTools
        from OCP.TopoDS import TopoDS_Shape

        shape = TopoDS_Shape()
        if not BRepTools.Read_s(shape, str(path), BRep_Builder()):
            raise RuntimeError(f"OpenCascade could not read {path.name} (not a valid BREP file?)")
        XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()).AddShape(shape)
    return doc


def _free_shapes(doc):
    from OCP.TDF import TDF_LabelSequence
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    labels = TDF_LabelSequence()
    tool.GetFreeShapes(labels)
    return [tool.GetShape_s(labels.Value(i)) for i in range(1, labels.Length() + 1)]


def _count(shape, kind) -> int:
    from OCP.TopExp import TopExp_Explorer

    n, ex = 0, TopExp_Explorer(shape, kind)
    while ex.More():
        n += 1
        ex.Next()
    return n


def _tessellate(shapes, size: float) -> None:
    from OCP.BRepMesh import BRepMesh_IncrementalMesh

    lin = max(size * 0.0015, 1e-4)  # ~0.15 % of the model size: smooth curves, modest triangle counts
    for s in shapes:
        BRepMesh_IncrementalMesh(s, lin, False, 0.35, True)


def _write_glb(doc, out: Path) -> str:
    """Write the glb; returns the up axis of what was written ("+Y" after conversion, else "+Z")."""
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt
    from OCP.Message import Message_ProgressRange
    from OCP.RWGltf import RWGltf_CafWriter
    from OCP.TCollection import TCollection_AsciiString
    from OCP.TColStd import TColStd_IndexedDataMapOfStringString

    writer = RWGltf_CafWriter(TCollection_AsciiString(str(out)), True)
    up = "+Z"
    try:  # CAD is millimetres, Z up; glTF is metres, Y up
        conv = writer.ChangeCoordinateSystemConverter()
        conv.SetInputLengthUnit(0.001)
        conv.SetInputCoordinateSystem(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)))
        up = "+Y"
    except Exception:  # noqa: BLE001 - older bindings: keep CAD axes, the viewer is told
        pass
    if not writer.Perform(doc, TColStd_IndexedDataMapOfStringString(), Message_ProgressRange()):
        raise RuntimeError("OpenCascade could not write the preview mesh")
    return up


def _fallback(path: Path, out: Path) -> int:
    """Geometry-only preview through CadQuery + trimesh, for files the XDE path cannot write."""
    import cadquery as cq
    import numpy as np
    import trimesh

    ext = path.suffix.lower()
    if ext in (".step", ".stp"):
        shape = cq.importers.importStep(str(path)).val()
    elif ext in (".brep", ".brp"):
        shape = cq.Shape.importBrep(str(path))
    else:
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.IGESControl import IGESControl_Reader

        r = IGESControl_Reader()
        if r.ReadFile(str(path)) != IFSelect_RetDone:
            raise RuntimeError(f"OpenCascade could not read {path.name} (not a valid IGES file?)")
        r.TransferRoots()
        shape = cq.Shape.cast(r.OneShape())
    bb = shape.BoundingBox()
    verts, tris = shape.tessellate(max(bb.DiagonalLength * 0.0015, 1e-4), 0.35)
    v = np.array([(p.x, p.y, p.z) for p in verts], dtype=np.float64) * 0.001
    v = v[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])  # Z-up millimetres → glTF (+Y up, metres)
    mesh = trimesh.Trimesh(v, np.array(tris, dtype=np.int64), process=False)
    mesh.export(str(out), file_type="glb")
    return len(tris)


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    src, out, info_path = Path(spec["input"]), Path(spec["output"]), Path(spec["info"])
    if src.suffix.lower() not in CAD_EXT:
        _ol.fail(f"{src.suffix} is not a CAD file this preview understands")
    if not src.is_file():
        _ol.fail(f"{src} does not exist")
    _ol.progress(0.1, f"Reading {src.name}")
    info: dict = {"source": src.name, "format": src.suffix[1:].upper()}
    tmp = out.with_name(out.stem + ".partial.glb")
    try:
        doc = _read_document(src)
        shapes = _free_shapes(doc)
        if not shapes:
            raise RuntimeError(f"{src.name} contains no shapes")
        from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID

        dims = [0.0, 0.0, 0.0]
        for s in shapes:
            d = _bbox_mm(s)
            dims = [max(a, b) for a, b in zip(dims, d)]
        size = math.sqrt(sum(d * d for d in dims)) or 1.0
        info.update({"solids": sum(_count(s, TopAbs_SOLID) for s in shapes),
                     "faces": sum(_count(s, TopAbs_FACE) for s in shapes),
                     "size_mm": [round(d, 3) for d in dims],
                     "colours": "from the file" if src.suffix.lower() in (".step", ".stp") else "none in this format"})
        _ol.progress(0.4, f"Tessellating {info['faces']} faces")
        _tessellate(shapes, size)
        _ol.progress(0.8, "Writing the preview mesh")
        info["up"] = _write_glb(doc, tmp)
    except Exception as e:  # noqa: BLE001 - try the geometry-only route before giving up
        _ol.log(f"OpenCascade XDE route failed ({e}); trying the geometry-only route")
        try:
            tris = _fallback(src, tmp)
            info.update({"triangles": tris, "colours": "not kept (geometry-only preview)", "up": "+Y"})
        except Exception as e2:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            _ol.fail(f"could not read {src.name}: {e2 if str(e2) else e}")
    if not tmp.is_file() or tmp.stat().st_size == 0:
        _ol.fail("the preview mesh is empty")
    tmp.replace(out)
    info_path.write_text(json.dumps(info), "utf-8")
    _ol.progress(1.0, "Preview ready")


if __name__ == "__main__":
    main()
