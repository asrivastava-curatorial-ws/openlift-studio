"""Shared by the image → shape tools (Hunyuan3D, PartCrafter): the object cut out on a plain square, and meshes made
smaller and written."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import _ol


class Bars:
    """Stands in for a pipeline's console bars: the first one covers the first range, the second the next …"""

    def __init__(self, ranges: list[tuple[float, float, str]]):
        self.ranges, self.k, self.i, self.total = ranges, -1, 0, 1

    def __call__(self, iterable=None, total=None, **_):
        self.k, self.i, self.total = min(self.k + 1, len(self.ranges) - 1), 0, max(1, int(total or 1))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, n: int = 1) -> None:
        self.i += n
        a, b, what = self.ranges[self.k]
        _ol.progress(a + (b - a) * min(1.0, self.i / self.total), f"{what} {self.i} of {self.total}")


def cut_out(spec, path: Path, fill: float = 0.9):
    """RGBA square with the object in the middle. A picture that has a transparent background already is used as it is;
    otherwise BiRefNet (MIT) removes the background."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path))
    alpha = np.asarray(im.convert("RGBA").getchannel("A"))
    if im.mode in ("RGBA", "LA", "P") and (alpha < 250).mean() > 0.01:
        rgba = np.asarray(im.convert("RGBA"))
    else:
        from image_cutout import BiRefNet, own_colours
        f = (spec.get("models") or {}).get("birefnet-general")
        if not f:
            _ol.fail("The background remover is not downloaded: open Engines and download BiRefNet for this tool.")
        f = Path(f)
        im = im.convert("RGB")
        if max(im.size) > 2048:
            im.thumbnail((2048, 2048), Image.LANCZOS)
        rgb = np.asarray(im)
        net = BiRefNet(spec.src / "BiRefNet", f if f.is_file() else next(f.rglob("*.pth")))
        a = net(rgb)
        del net
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        rgba = np.dstack([own_colours(rgb, a), (np.clip((a - 0.04) / 0.92, 0, 1) * 255).round().astype(np.uint8)])
    ys, xs = np.nonzero(rgba[..., 3] > 128)
    if len(ys) < 100:
        _ol.fail(f"{path.name}: no object stands out from the background.")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = round(max(x1 - x0, y1 - y0) / fill)
    out = np.zeros((side, side, 4), np.uint8)
    ox, oy = (side - (x1 - x0)) // 2, (side - (y1 - y0)) // 2
    out[oy:oy + y1 - y0, ox:ox + x1 - x0] = rgba[y0:y1, x0:x1]
    return Image.fromarray(out, "RGBA")


def on_white(rgba):
    from PIL import Image
    return Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")


def simplify(mesh, faces: int):
    """Quadric decimation (MeshLab), keeping the shape."""
    if faces <= 0 or len(mesh.faces) <= faces:
        return mesh
    import pymeshlab
    import trimesh
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int32)))
    ms.meshing_merge_close_vertices()
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(faces), preservenormal=True, preservetopology=False)
    m = ms.current_mesh()
    return trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=False)


def drop_crumbs(mesh, share: float = 0.002):
    """Remove floating specks: pieces with less than this share of the triangles."""
    import trimesh
    lab = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    n = np.bincount(lab)
    keep = n[lab] >= max(8, share * len(mesh.faces))
    if keep.all():
        return mesh
    mesh = mesh.copy()
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    return mesh
