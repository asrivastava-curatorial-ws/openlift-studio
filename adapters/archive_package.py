"""Archival package for a digitised object: a BagIt bag (RFC 8493) holding the results as glTF + PLY,
descriptive metadata (Dublin Core), paradata (how every file was made), SHA-256 fixity and a printable
digitisation report.

Environment: cad (trimesh, numpy, Pillow).
Inputs: inputs.files (results: meshes, splats, CAD files, images, anything else), plus the records of the
        jobs that made them (spec["source_jobs"], added by the worker).
Outputs: bag_dir, report_path, bag_zip
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import os
import re
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import _ol

MESH_EXT = {".glb", ".gltf", ".obj", ".stl", ".ply", ".off"}
CAD_EXT = {".step", ".stp", ".iges", ".igs", ".brep", ".brp"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".svg"}
VIEWS = {"front": (0.0, 0.0), "right": (90.0, 0.0), "top": (0.0, 89.0), "three-quarter": (35.0, 25.0)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")[:64] or "object"


def up_matrix(up: str) -> np.ndarray:
    """Rotation that turns the file's up axis into +Y."""
    up = (up or "+Y").upper().replace(" ", "")
    if up.startswith("-Y"):
        return np.diag([1.0, -1.0, -1.0])
    if up.startswith("+Z") or up == "Z":
        return np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    if up.startswith("-Z"):
        return np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    return np.eye(3)


def render(points: np.ndarray, colors: np.ndarray, normals: np.ndarray | None, az: float, el: float,
           size: int = 420, radii: np.ndarray | None = None) -> "Image.Image":
    """Orthographic point rendering with a depth buffer and simple lighting (no GPU, no OpenGL)."""
    from PIL import Image
    a, e = np.radians(az), np.radians(el)
    Ry = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    R = Rx @ Ry
    P = (points - points.mean(0)) @ R.T
    q = 1.0 if normals is None else 0.0         # splats and point clouds: frame the dense part, not stray floaters
    lo, hi = np.percentile(P[:, :2], q, axis=0), np.percentile(P[:, :2], 100 - q, axis=0)
    span = max(hi[0] - lo[0], hi[1] - lo[1], 1e-9) * (1.08 if q else 1.0)
    s = (size * 0.88) / span
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    fx = (P[:, 0] - cx) * s + size / 2
    fy = size / 2 - (P[:, 1] - cy) * s
    inside = (fx >= 0) & (fx < size) & (fy >= 0) & (fy < size)
    P, fx, fy, colors = P[inside], fx[inside], fy[inside], colors[inside]
    if normals is not None:
        normals = normals[inside]
    rad = np.ones(len(P), int) if radii is None else np.clip(np.rint(radii[inside] * s), 1, 6).astype(int)
    ix, iy = fx.astype(int), fy.astype(int)
    col = colors[:, :3].astype(np.float32)
    if normals is not None:
        n = normals @ R.T
        light = np.array([0.35, 0.55, 0.76])
        shade = 0.35 + 0.65 * np.clip(np.abs(n @ light), 0, 1)
        col = col * shade[:, None]
    else:
        d = P[:, 2]
        col = col * (0.7 + 0.3 * (d - d.min()) / max(np.ptp(d), 1e-9))[:, None]
    # every point covers a small disc (its splat size); far first, near last: the nearest wins each pixel
    px, py, dz, ci = [], [], [], []
    for dy in range(-6, 7):
        for dx in range(-6, 7):
            r2 = dx * dx + dy * dy
            sel = rad * rad >= max(r2, 1) if r2 else np.ones(len(rad), bool)
            if not sel.any():
                continue
            idx = np.nonzero(sel)[0]
            px.append(np.clip(ix[idx] + dx, 0, size - 1))
            py.append(np.clip(iy[idx] + dy, 0, size - 1))
            dz.append(P[idx, 2] - 1e-6 * r2)       # the disc centre beats its own rim
            ci.append(idx)
    px, py, dz, ci = np.concatenate(px), np.concatenate(py), np.concatenate(dz), np.concatenate(ci)
    order = np.argsort(dz)
    img = np.full((size, size, 3), 246, np.uint8)
    img[py[order], px[order]] = np.clip(col[ci[order]], 0, 255).astype(np.uint8)
    # close one-pixel gaps between samples: empty pixels take the median of their neighbours
    from PIL import ImageFilter
    im = Image.fromarray(img)
    mask = Image.fromarray(((img != 246).any(-1) * 255).astype(np.uint8))
    return Image.composite(im, im.filter(ImageFilter.MedianFilter(3)), mask)


def samples_for(path: Path, up: str):
    """(points, colours, normals or None, info) for a mesh, a point cloud or a Gaussian splat."""
    import trimesh
    import _bake
    ext = path.suffix.lower()
    if ext == ".ply" and _is_splat(path):
        import _splat
        g = _splat.load(path)
        op = _splat.sigmoid(g["opacities"]).reshape(-1)
        keep = op > 0.25
        pts = g["means"][keep]
        col = np.clip((0.5 + _splat.SH_C0 * g["sh0"][keep]) * 255, 0, 255)
        rad = np.exp(g["scales"][keep]).max(1) * 1.5
        if len(pts) > 600_000:
            idx = np.random.default_rng(0).choice(len(pts), 600_000, replace=False)
            pts, col, rad = pts[idx], col[idx], rad[idx]
        return pts @ up_matrix(up).T, col, rad, {"kind": "Gaussian splat", "splats": int(len(g["means"]))}
    loaded = trimesh.load(str(path), force="scene")
    _ol.keep_vertex_colors(loaded)
    meshes = [g for g in loaded.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    if meshes:
        areas = np.array([m.area for m in meshes])
        P, C, N = [], [], []
        for m, a in zip(meshes, areas):
            k = max(2000, int(400_000 * a / max(areas.sum(), 1e-12)))
            p_, c_, n_ = _bake.surface_samples(m, k, _bake.mesh_colors)
            P.append(p_)
            C.append(c_)
            N.append(n_)
        R = up_matrix(up)
        info = {"kind": "Mesh", "triangles": int(sum(len(m.faces) for m in meshes)),
                "vertices": int(sum(len(m.vertices) for m in meshes))}
        allm = trimesh.util.concatenate(meshes)
        info["watertight"] = bool(allm.is_watertight)
        info["extent"] = [round(float(x), 4) for x in (allm.extents @ np.abs(R.T))]
        return np.concatenate(P) @ R.T, np.concatenate(C), np.concatenate(N) @ R.T, info
    clouds = [g for g in loaded.dump() if isinstance(g, trimesh.PointCloud)]
    if clouds:
        pts = np.concatenate([c.vertices for c in clouds])
        cols = np.concatenate([c.colors[:, :3] if len(getattr(c, "colors", [])) else np.full((len(c.vertices), 3), 120)
                               for c in clouds])
        return pts @ up_matrix(up).T, cols, None, {"kind": "Point cloud", "points": int(len(pts))}
    raise ValueError("no geometry")


def _is_splat(path: Path) -> bool:
    try:
        head = path.open("rb").read(4096)
    except OSError:
        return False
    return b"f_dc_0" in head and b"opacity" in head


def png_data_uri(img) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=False)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    items = spec.input_list("files")
    if not items:
        _ol.fail("Choose the files to archive (results from the Library or a job).")
    t0 = time.time()
    now = datetime.now(timezone.utc)
    meta_in = spec.get("input_meta") or {}
    jobs = spec.get("source_jobs") or []
    title = str(p.get("title") or "").strip() or items[0].stem.replace("_", " ")
    ident = str(p.get("identifier") or "").strip()
    name = slug(ident or title)
    bag = spec.out_dir("archive") / name
    if bag.exists():
        shutil.rmtree(bag)
    data = bag / "data"
    (data / "model").mkdir(parents=True)
    (data / "views").mkdir()
    files: list[dict] = []
    conversions: list[dict] = []
    objects: list[dict] = []
    seen: set[str] = set()

    def add(src: Path, rel: str, role: str) -> Path:
        dst = data / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel in seen:
            stem, ext = os.path.splitext(rel)
            n = 2
            while f"{stem}-{n}{ext}" in seen:
                n += 1
            rel = f"{stem}-{n}{ext}"
            dst = data / rel
        seen.add(rel)
        shutil.copyfile(src, dst)
        files.append({"path": f"data/{rel}", "role": role, "source": str(src)})
        return dst

    for i, src in enumerate(items):
        _ol.progress(0.05 + 0.5 * i / len(items), f"Adding {src.name}")
        if src.is_dir():
            _ol.warn(f"{src.name} is a folder; archive its files individually.")
            continue
        ext = src.suffix.lower()
        up = (meta_in.get(str(src)) or {}).get("up") or ("-Y" if ext in (".ply", ".spz") and _is_splat(src) else "+Y")
        label = (meta_in.get(str(src)) or {}).get("label") or src.name
        if ext in MESH_EXT and not _is_splat(src):
            import trimesh
            add(src, f"model/original/{src.name}", "original")
            try:
                sc = trimesh.load(str(src), force="scene")
                _ol.keep_vertex_colors(sc)
                stem = slug(src.stem)
                if ext != ".glb":
                    glb = data / "model" / f"{stem}.glb"
                    sc.export(str(glb), file_type="glb")
                    files.append({"path": f"data/model/{glb.name}", "role": "access copy (glTF 2.0 binary)", "source": str(src)})
                    conversions.append({"from": src.name, "to": glb.name, "tool": f"trimesh {trimesh.__version__}"})
                if ext != ".ply":
                    m = sc.to_mesh() if hasattr(sc, "to_mesh") else sc.dump(concatenate=True)
                    ply = data / "model" / f"{stem}.ply"
                    m.export(str(ply), file_type="ply", encoding="binary")
                    files.append({"path": f"data/model/{ply.name}", "role": "preservation copy (PLY, binary)", "source": str(src)})
                    conversions.append({"from": src.name, "to": ply.name, "tool": f"trimesh {trimesh.__version__}"})
            except Exception as e:  # noqa: BLE001
                _ol.warn(f"{src.name}: conversion to glTF/PLY failed ({e}); the original is archived as it is.")
        elif ext in (".ply", ".spz", ".splat"):
            add(src, f"model/{src.name}", "Gaussian splat")
        elif ext in CAD_EXT:
            add(src, f"cad/{src.name}", "CAD (exchange format)")
        elif ext in IMAGE_EXT:
            add(src, f"images/{src.name}", "image")
        else:
            add(src, f"other/{src.name}", "other")
        if ext in MESH_EXT or ext in (".spz",):
            try:
                pts, cols, extra, info = samples_for(src, up) if ext != ".spz" else _spz_samples(src, up)
                splat = info["kind"].startswith("Gaussian")
                nrms, radii = (None, extra) if splat else (extra, None)
                views = []
                for vname, (az, el) in VIEWS.items():
                    img = render(pts, cols, nrms, az, el, radii=radii)
                    vp = data / "views" / f"{slug(src.stem)}_{vname}.png"
                    img.save(vp)
                    files.append({"path": f"data/views/{vp.name}", "role": f"view ({vname})", "source": str(src)})
                    views.append({"name": vname, "file": vp})
                objects.append({"file": src.name, "label": label, "info": info, "views": views})
            except Exception as e:  # noqa: BLE001
                _ol.log(f"(no views of {src.name}: {e})")
    if p.get("include_sources", False):
        for j in jobs:
            for key, val in (j.get("inputs") or {}).items():
                for it in (val if isinstance(val, list) else [val]):
                    s = Path(str(it))
                    srcs = [x for x in sorted(s.iterdir()) if x.is_file()] if s.is_dir() else ([s] if s.is_file() else [])
                    for x in srcs[:2000]:
                        add(x, f"sources/{slug(j.get('id', 'job'))}/{x.name}", "capture source")
    _ol.progress(0.6, "Writing metadata and paradata")
    subjects = [s.strip() for s in re.split(r"[,;]", str(p.get("subject") or "")) if s.strip()]
    metadata = {
        "@context": {"dc": "http://purl.org/dc/elements/1.1/", "dcterms": "http://purl.org/dc/terms/"},
        "dc:title": title,
        "dc:identifier": ident or None,
        "dc:creator": str(p.get("creator") or "").strip() or None,
        "dc:publisher": str(p.get("institution") or "").strip() or None,
        "dc:subject": subjects,
        "dc:description": str(p.get("description") or "").strip() or None,
        "dc:coverage": str(p.get("place") or "").strip() or None,
        "dc:date": str(p.get("date") or "").strip() or None,
        "dc:rights": str(p.get("rights") or "").strip() or None,
        "dcterms:license": str(p.get("licence") or "").strip() or None,
        "dc:type": "3D model (digital surrogate)",
        "dc:format": sorted({_mime(Path(f["path"])) for f in files}),
        "dcterms:created": now.isoformat(timespec="seconds"),
    }
    metadata = {k: v for k, v in metadata.items() if v not in (None, [], "")}
    paradata = {
        "software": {"name": "OpenLift Studio", "version": spec.get("app_version", "")},
        "packaged": now.isoformat(timespec="seconds"),
        "jobs": [_job_record(j) for j in jobs],
        "conversions": conversions,
        "files": [],
    }
    (data / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), "utf-8")
    for f in files:
        fp = bag / f["path"]
        f["bytes"] = fp.stat().st_size
        f["sha256"] = sha256(fp)
    paradata["files"] = files
    (data / "paradata.json").write_text(json.dumps(paradata, ensure_ascii=False, indent=2), "utf-8")
    _ol.progress(0.75, "Writing the digitisation report")
    report = data / "report.html"
    report.write_text(report_html(metadata, paradata, objects, jobs, bag), "utf-8")
    _ol.progress(0.85, "Writing BagIt manifests")
    write_bag(bag, p, title, ident, now)
    _ol.artifact("file", report, "Digitisation report (HTML, printable)")
    _ol.artifact("folder", bag, "Archival package (BagIt)")
    zpath = None
    if p.get("zip", True):
        zpath = bag.parent / f"{name}.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
            for f in sorted(bag.rglob("*")):
                if f.is_file():
                    z.write(f, Path(name) / f.relative_to(bag))
        _ol.artifact("file", zpath, f"Archival package, zipped ({zpath.stat().st_size / 1e6:.1f} MB)")
    total = sum(f["bytes"] for f in files)
    _ol.metric("files", len(files))
    _ol.metric("payload", f"{total / 1e6:.1f} MB")
    _ol.metric("source jobs", len(jobs))
    _ol.output("bag_dir", str(bag))
    _ol.output("report_path", str(report))
    if zpath:
        _ol.output("bag_zip", str(zpath))
    _ol.progress(1.0, f"Archival package ready in {time.time() - t0:.0f}s")


def _spz_samples(path: Path, up: str):
    import _splat
    g = _splat.load(path)
    op = _splat.sigmoid(g["opacities"]).reshape(-1)
    keep = op > 0.25
    col = np.clip((0.5 + _splat.SH_C0 * g["sh0"][keep]) * 255, 0, 255)
    rad = np.exp(g["scales"][keep]).max(1) * 1.5
    return g["means"][keep] @ up_matrix(up).T, col, rad, {"kind": "Gaussian splat (SPZ)", "splats": int(len(g["means"]))}


def _mime(p: Path) -> str:
    return {".glb": "model/gltf-binary", ".gltf": "model/gltf+json", ".ply": "application/x-ply",
            ".obj": "model/obj", ".stl": "model/stl", ".step": "model/step", ".stp": "model/step",
            ".iges": "model/iges", ".igs": "model/iges", ".png": "image/png", ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg", ".json": "application/json", ".html": "text/html", ".spz": "application/octet-stream",
            ".svg": "image/svg+xml", ".webp": "image/webp", ".tif": "image/tiff", ".tiff": "image/tiff"}.get(
        p.suffix.lower(), "application/octet-stream")


def _job_record(j: dict) -> dict:
    steps = []
    for s in j.get("steps") or []:
        secs = round(s["ended"] - s["started"], 1) if s.get("started") and s.get("ended") else None
        steps.append({"title": s.get("title"), "engine": s.get("backend"), "status": s.get("status"),
                      "seconds": secs, "metrics": s.get("metrics") or {}})
    return {"id": j.get("id"), "title": j.get("title"), "tool": j.get("pipeline"), "status": j.get("status"),
            "created": j.get("created"), "started": j.get("started"), "ended": j.get("ended"),
            "inputs": j.get("inputs"), "settings": j.get("params"), "steps": steps,
            "warnings": j.get("warnings") or [], "provenance": j.get("provenance") or {}}


def report_html(meta: dict, para: dict, objects: list[dict], jobs: list[dict], bag: Path) -> str:
    e = html.escape

    def row(k, v):
        return f"<tr><th>{e(str(k))}</th><td>{e(str(v))}</td></tr>" if v not in (None, "", []) else ""

    parts = [f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{e(meta.get('dc:title', ''))} — digitisation report</title>
<style>body{{font:14px/1.45 "Noto Sans",Arial,sans-serif;color:#1f2328;max-width:980px;margin:24px auto;padding:0 18px}}
h1{{font-size:24px;margin:0 0 4px}}h2{{font-size:17px;margin:26px 0 8px;border-bottom:1px solid #d0d7de;padding-bottom:4px}}
table{{border-collapse:collapse;width:100%;margin:6px 0}}th,td{{text-align:left;vertical-align:top;padding:4px 8px;border-bottom:1px solid #eaeef2}}
th{{width:220px;color:#59636e;font-weight:600}}.views{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}}
.views figure{{margin:0;text-align:center;font-size:12px;color:#59636e}}.views img{{width:100%;border:1px solid #d0d7de;border-radius:6px}}
code{{font:12px "JetBrains Mono",monospace;word-break:break-all}}.muted{{color:#59636e}}@media print{{h2{{break-after:avoid}}}}</style></head><body>
<h1>{e(meta.get('dc:title', ''))}</h1><div class="muted">Digitisation report · {e(para['packaged'][:10])} · {e(para['software']['name'])} {e(para['software']['version'])}</div>
<h2>Object</h2><table>{row('Identifier', meta.get('dc:identifier'))}{row('Description', meta.get('dc:description'))}
{row('Subject', ', '.join(meta.get('dc:subject', [])))}{row('Creator', meta.get('dc:creator'))}{row('Institution', meta.get('dc:publisher'))}
{row('Place', meta.get('dc:coverage'))}{row('Date', meta.get('dc:date'))}{row('Rights', meta.get('dc:rights'))}{row('Licence', meta.get('dcterms:license'))}</table>"""]
    for o in objects:
        parts.append(f"<h2>{e(o['label'])}</h2><table>" + "".join(row(k.replace('_', ' ').capitalize(), v) for k, v in o["info"].items()) + "</table>")
        if o["views"]:
            from PIL import Image
            parts.append('<div class="views">' + "".join(
                f'<figure><img alt="{e(v["name"])}" src="{png_data_uri(Image.open(v["file"]))}"><figcaption>{e(v["name"])}</figcaption></figure>'
                for v in o["views"]) + "</div>")
    if jobs:
        parts.append("<h2>How it was made</h2>")
        for j in jobs:
            pv = j.get("provenance") or {}
            hw = pv.get("hardware") or {}
            hw_text = ", ".join(str(x) for x in (hw.get("gpu"), f"{hw.get('vram_gb')} GB VRAM" if hw.get("vram_gb") else None,
                                                 hw.get("cpu"), f"{hw.get('ram_gb')} GB RAM" if hw.get("ram_gb") else None,
                                                 hw.get("os")) if x) if isinstance(hw, dict) else str(hw)
            run_time = f"{pv['seconds']} s" if pv.get("seconds") else ""
            parts.append("<h3>" + e(str(j.get("title"))) + "</h3><table>" + row("Tool", j.get("pipeline"))
                         + row("Status", j.get("status")) + row("Run time", run_time) + row("Hardware", hw_text)
                         + row("OpenLift", pv.get("app")) + "</table>")
            steps = [s for s in j.get("steps") or [] if s.get("backend")]
            if steps:
                parts.append("<table><tr><th>Step</th><td><b>Engine · result</b></td></tr>" + "".join(
                    f"<tr><th>{e(str(s.get('title')))}</th><td>{e(str(s.get('backend')))}"
                    + (" · " + e(", ".join(f"{k}: {v}" for k, v in (s.get('metrics') or {}).items())) if s.get('metrics') else "")
                    + "</td></tr>" for s in steps) + "</table>")
            eng = pv.get("engines") or {}
            if eng:
                parts.append("<table><tr><th>Engine</th><td><b>Versions and weights</b></td></tr>" + "".join(
                    f"<tr><th>{e(v.get('title', k))}</th><td>"
                    + e("; ".join([f"recipe {v.get('recipe')}" if v.get('recipe') else ""]
                                  + [f"{a} @ {str(b)[:12]}" for a, b in (v.get('sources') or {}).items()]
                                  + [f"weights {m.get('repo', mid)} @ {str(m.get('commit', ''))[:12]}" for mid, m in (v.get('models') or {}).items()]
                                  + [f"licence: {v.get('licence')}" if v.get('licence') else ""]).strip("; "))
                    + "</td></tr>" for k, v in eng.items()) + "</table>")
            settings = {k: v for k, v in (j.get("params") or {}).items() if v not in ("", None, 0, False)}
            if settings:
                parts.append("<details><summary>Settings</summary><table>" + "".join(row(k, v) for k, v in settings.items()) + "</table></details>")
    parts.append("<h2>Files and fixity (SHA-256)</h2><table>" + "".join(
        f"<tr><th>{e(f['role'])}</th><td><code>{e(f['path'])}</code><br><span class='muted'>{f['bytes']:,} bytes · "
        f"<code>{f['sha256']}</code></span></td></tr>" for f in para["files"]) + "</table>")
    parts.append("<p class='muted'>This folder is a BagIt bag (RFC 8493): bagit.txt, bag-info.txt and the SHA-256 manifests "
                 "let any archive verify that no file has changed. metadata.json holds Dublin Core terms; paradata.json "
                 "records every processing step, engine version, model weight and setting.</p></body></html>")
    return "\n".join(parts)


def write_bag(bag: Path, p: dict, title: str, ident: str, now) -> None:
    data = bag / "data"
    payload = sorted(f for f in data.rglob("*") if f.is_file())
    lines, octets = [], 0
    for f in payload:
        octets += f.stat().st_size
        lines.append(f"{sha256(f)}  {f.relative_to(bag).as_posix()}")
    (bag / "manifest-sha256.txt").write_text("\n".join(lines) + "\n", "utf-8")
    (bag / "bagit.txt").write_text("BagIt-Version: 1.0\nTag-File-Character-Encoding: UTF-8\n", "utf-8")
    info = [("Bag-Software-Agent", "OpenLift Studio"), ("Bagging-Date", now.date().isoformat()),
            ("Payload-Oxum", f"{octets}.{len(payload)}"), ("External-Description", title)]
    if ident:
        info.append(("External-Identifier", ident))
    if p.get("institution"):
        info.append(("Source-Organization", str(p["institution"]).strip()))
    if p.get("creator"):
        info.append(("Contact-Name", str(p["creator"]).strip()))
    (bag / "bag-info.txt").write_text("".join(f"{k}: {' '.join(str(v).split())}\n" for k, v in info), "utf-8")
    tags = [f"{sha256(bag / t)}  {t}" for t in ("bagit.txt", "bag-info.txt", "manifest-sha256.txt")]
    (bag / "tagmanifest-sha256.txt").write_text("\n".join(tags) + "\n", "utf-8")


if __name__ == "__main__":
    main()
