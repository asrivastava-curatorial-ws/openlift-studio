"""Package a model or splat as an offline exhibit: a touch-screen kiosk app with hotspots, three
languages and narration, plus WebXR (Quest) — as one HTML file and as a folder in the
"openlift-exhibit/1" format that OpenExhibit Studio and any web server can run.

Environment: cad (standard library + Pillow). The viewer itself (three.js + Spark, offline) is the
template adapters/assets/exhibit-viewer.html, built from ui/exhibit/.
Inputs: inputs.model (mesh or splat), inputs.audio (optional narration: name.en.mp3, name.hi.mp3, ...),
        or the previous step's output named by params.source_output (an optimised GLB or a finished SPZ).
Outputs: exhibit_dir, exhibit_html, exhibit_zip
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import _ol

FORMAT = "openlift-exhibit/1"
LANGS = ["en", "hi", "kn"]
LANG_NAMES = {"en": "English", "hi": "हिन्दी", "kn": "ಕನ್ನಡ"}
AUDIO_EXT = {".mp3", ".wav", ".ogg", ".m4a", ".opus", ".flac"}
MESH_EXT = {".glb", ".gltf", ".obj", ".stl", ".ply"}
SPLAT_EXT = {".spz", ".splat", ".ply"}
TEMPLATE = Path(__file__).resolve().parent / "assets" / "exhibit-viewer.html"
DATA_TAG = '<script id="openlift-exhibit" type="application/json">{}</script>'
ASSETS_TAG = "<!--OPENLIFT-ASSETS-->"
README = """OpenLift exhibit: {title}
Made with OpenLift Studio {version} on {date}. Format: {fmt} (exhibit.json describes everything).

TOUCH-SCREEN KIOSK (no server needed)
  Open the single file "{single}" in Chrome, Edge or Firefox. Full-screen kiosk:
    Linux:   google-chrome --kiosk --app="file://$PWD/{single}"
    Windows: "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe" --kiosk --app="file:///C:/path/to/{single}"
  Or add this folder as an exhibit in OpenExhibit Studio.

FROM THIS FOLDER (web server, tablets on the museum network, Quest)
  python3 serve.py            (then open http://<this PC's address>:8000 on any device)

META QUEST (WebXR, true scale)
  WebXR needs https:// or localhost. With the headset on USB (developer mode):
    adb reverse tcp:8000 tcp:8000
  then open http://localhost:8000 in the Quest browser and press "View in your room" (AR) or "VR".
  Or copy the folder to any HTTPS web server.

Languages: {langs}. The exhibit returns to its start after {idle} s without a touch.
"""
SERVE = '''"""Serve this exhibit folder: python3 serve.py [port] — then open http://<this PC>:8000"""
import functools, http.server, os, socket, sys
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".glb": "model/gltf-binary",
                      ".spz": "application/octet-stream", ".js": "text/javascript", ".json": "application/json"}


handler = functools.partial(Handler, directory=os.path.dirname(os.path.abspath(__file__)))
try:
    ip = socket.gethostbyname(socket.gethostname())
except OSError:
    ip = "127.0.0.1"
print(f"Exhibit at http://localhost:{port}  (other devices: http://{ip}:{port})  — Ctrl+C to stop")
http.server.ThreadingHTTPServer(("0.0.0.0", port), handler).serve_forever()
'''


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")[:48] or "exhibit"


def texts(p: dict, key: str) -> dict:
    return {lg: str(p.get(f"{key}_{lg}") or "").strip() for lg in LANGS if str(p.get(f"{key}_{lg}") or "").strip()}


def lang_of(name: str) -> str | None:
    parts = name.lower().split(".")
    for part in reversed(parts[:-1]):
        if part in LANGS:
            return part
    return None


def transform_point(T, v):
    x, y, z = v
    return [T[0][0] * x + T[0][1] * y + T[0][2] * z + T[0][3], T[1][0] * x + T[1][1] * y + T[1][2] * z + T[1][3],
            T[2][0] * x + T[2][1] * y + T[2][2] * z + T[2][3]]


def transform_dir(T, v):
    x, y, z = v
    return [T[0][0] * x + T[0][1] * y + T[0][2] * z, T[1][0] * x + T[1][1] * y + T[1][2] * z,
            T[2][0] * x + T[2][1] * y + T[2][2] * z]


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    original = spec.input_list("model")[0] if spec.inputs.get("model") else None
    model = original
    if p.get("source_output") and spec.outputs.get(p["source_output"]):
        model = Path(spec.outputs[p["source_output"]])
    if model is None or not model.exists():
        _ol.fail("No model to package.")
    inside = bool(((spec.get("input_meta") or {}).get(str(original)) or {}).get("inside")) if original else False
    if not TEMPLATE.exists():
        _ol.fail(f"The exhibit viewer is missing ({TEMPLATE.name}); reinstall OpenLift Studio.")
    t0 = time.time()
    ann = (spec.get("annotations") or {}).get(str(original), {}) if original else {}
    meta = (spec.get("input_meta") or {}).get(str(original), {}) if original else {}
    ext = model.suffix.lower()
    is_splat = ext in (".spz", ".splat") or (ext == ".ply" and meta.get("kind") in ("splat", None) and _is_splat_ply(model))
    kind = "splat" if is_splat else "mesh"
    if kind == "mesh" and ext not in MESH_EXT:
        _ol.fail(f"{model.name}: package a GLB, glTF, OBJ, STL or PLY model, or a splat (.spz / .ply / .splat).")
    up = ann.get("up") or meta.get("up") or ("-Y" if kind == "splat" else "+Y")
    if kind == "mesh" and model != original:
        up = "+Y"          # the optimiser writes glTF (Y up); the up-axis conversion is in its transform
    T = spec.outputs.get("transform") if model != original else None
    title = texts(p, "title") or {"en": (original or model).stem.replace("_", " ")}
    langs = [lg for lg in LANGS if lg in (p.get("languages") or "en+hi+kn").split("+")] or ["en"]
    default = p.get("default_language", "en")
    if default not in langs:
        default = langs[0]
    name = slug(title.get("en") or next(iter(title.values())))
    out_root = spec.out_dir("exhibit")
    folder = out_root / name
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "assets").mkdir(parents=True)
    (folder / "audio").mkdir()
    asset_file = f"assets/model{ext}" if kind == "mesh" else f"assets/scene{ext}"
    _ol.progress(0.1, f"Copying {model.name}")
    shutil.copyfile(model, folder / asset_file)
    if kind == "mesh" and ext == ".gltf":
        _ol.fail("Package a .glb (single file) rather than a .gltf with separate files; use Scan optimiser first.")
    files = [asset_file]

    def add_audio(src: str | Path, stem: str) -> str | None:
        s = Path(src)
        if not s.exists() or s.suffix.lower() not in AUDIO_EXT:
            _ol.warn(f"Narration file not found or not audio: {s}")
            return None
        rel = f"audio/{stem}{s.suffix.lower()}"
        shutil.copyfile(s, folder / rel)
        files.append(rel)
        return rel

    narration = {}
    for a in spec.input_list("audio"):
        lg = lang_of(a.name) or default
        rel = add_audio(a, f"intro.{lg}")
        if rel:
            narration[lg] = rel
    spoken = {}  # narration made by the ‘Speak the texts’ step (tts.py), for texts without a recording
    if spec.outputs.get("narration_map"):
        try:
            spoken = json.loads(Path(spec.outputs["narration_map"]).read_text("utf-8"))
        except (OSError, ValueError):
            _ol.warn("The spoken narration could not be read; packaging without it.")
    for lg, path in (spoken.get("intro") or {}).items():
        if lg in langs and lg not in narration:
            rel = add_audio(path, f"intro.{lg}")
            if rel:
                narration[lg] = rel
    hotspots = []
    for i, h in enumerate(ann.get("hotspots") or []):
        pos, nrm, view = h.get("position"), h.get("normal"), h.get("view")
        if not pos or len(pos) != 3:
            continue
        if T:
            pos = transform_point(T, pos)
            nrm = transform_dir(T, nrm) if nrm else None
            if view:
                view = {"position": transform_point(T, view["position"]), "target": transform_point(T, view["target"])}
        hid = re.sub(r"[^A-Za-z0-9_-]", "", str(h.get("id") or f"h{i + 1}")) or f"h{i + 1}"
        audio = {}
        recorded = dict(h.get("audio") or {})
        for lg, path in ((spoken.get("hotspots") or {}).get(hid) or {}).items():
            recorded.setdefault(lg, path)
        for lg, path in recorded.items():
            if lg in LANGS and path:
                rel = add_audio(path, f"{hid}.{lg}")
                if rel:
                    audio[lg] = rel
        hotspots.append({"id": hid, "position": [round(float(x), 6) for x in pos],
                         "normal": [round(float(x), 5) for x in nrm] if nrm else None, "view": view,
                         "title": {k: v for k, v in (h.get("title") or {}).items() if v},
                         "text": {k: v for k, v in (h.get("text") or {}).items() if v}, "audio": audio})
    scale = ann.get("scale_mm_per_unit") or (float(p["real_mm_per_unit"]) if float(p.get("real_mm_per_unit") or 0) > 0 else None)
    exhibit = {
        "format": FORMAT,
        "generator": f"OpenLift Studio {spec.get('app_version', '')}".strip(),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": title,
        "description": texts(p, "text"),
        "credit": str(p.get("credit") or "").strip(),
        "languages": langs,
        "language_names": {lg: LANG_NAMES[lg] for lg in langs},
        "default_language": default,
        "model": {"type": kind, "file": asset_file, "up": up, "scale_mm_per_unit": scale,
                  "home_view": ann.get("home_view"),
                  # a scene made from one picture: visitors stand at its origin and look around
                  **({"inside": True, "eye_height": float(meta.get("eye") or 1.6)} if inside else {})},
        "hotspots": hotspots,
        "narration": narration,
        "kiosk": {"idle_seconds": int(p.get("idle_seconds", 90)), "auto_rotate": bool(p.get("auto_rotate", True)),
                  "attract": bool(p.get("attract", True)), "background": p.get("background", "#0d1117"),
                  "touch_hint": True},
        "xr": {"mode": p.get("xr", "ar")},
        "source": {"file": (original or model).name, "app": "OpenLift Studio"},
    }
    data = json.dumps(exhibit, ensure_ascii=False, indent=1)
    (folder / "exhibit.json").write_text(data, "utf-8")
    template = TEMPLATE.read_text("utf-8")
    if DATA_TAG not in template or ASSETS_TAG not in template:
        _ol.fail("The exhibit viewer template is damaged (placeholders missing).")
    safe = data.replace("</", "<\\/")
    page = template.replace(DATA_TAG, f'<script id="openlift-exhibit" type="application/json">{safe}</script>')
    (folder / "index.html").write_text(page.replace(ASSETS_TAG, ""), "utf-8")
    (folder / "serve.py").write_text(SERVE, "utf-8")
    total = sum((folder / f).stat().st_size for f in files)
    single = None
    limit = float(p.get("single_file_mb", 200)) * 1e6
    if p.get("single_file", True):
        if total > limit:
            _ol.warn(f"The assets are {total / 1e6:.0f} MB, over the {limit / 1e6:.0f} MB limit for one HTML file; "
                     "use the folder (serve.py) instead, or optimise the model first.")
        else:
            _ol.progress(0.6, "Writing the single-file exhibit")
            blobs = []
            for f in files:
                b64 = base64.b64encode((folder / f).read_bytes()).decode("ascii")
                blobs.append(f'<script type="application/octet-stream" id="asset:{f}">{b64}</script>')
            single = out_root / f"{name}.html"
            single.write_text(page.replace(ASSETS_TAG, "\n".join(blobs)), "utf-8")
    (folder / "README.txt").write_text(README.format(
        title=title.get("en") or name, version=spec.get("app_version", ""), date=exhibit["created"][:10], fmt=FORMAT,
        single=f"../{single.name}" if single else "index.html", langs=", ".join(LANG_NAMES[lg] for lg in langs),
        idle=exhibit["kiosk"]["idle_seconds"]), "utf-8")
    zpath = None
    if p.get("zip", True):
        _ol.progress(0.8, "Zipping the folder")
        zpath = out_root / f"{name}.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(folder.rglob("*")):
                if f.is_file():
                    z.write(f, Path(name) / f.relative_to(folder))
            if single:
                z.write(single, Path(name) / single.name)
    if single:
        _ol.artifact("file", single, f"Exhibit — one HTML file ({single.stat().st_size / 1e6:.1f} MB, opens offline)",
                     exhibit=True)
    _ol.artifact("folder", folder, "Exhibit folder (openlift-exhibit/1, for OpenExhibit Studio and web servers)")
    if zpath:
        _ol.artifact("file", zpath, f"Exhibit, zipped ({zpath.stat().st_size / 1e6:.1f} MB)")
    _ol.metric("model", f"{kind} · {total / 1e6:.1f} MB")
    _ol.metric("hotspots", len(hotspots))
    _ol.metric("languages", ", ".join(LANG_NAMES[lg] for lg in langs))
    if narration or any(h["audio"] for h in hotspots):
        _ol.metric("narration", f"{len(narration) + sum(len(h['audio']) for h in hotspots)} file(s)")
    if not hotspots:
        _ol.log("No hotspots: add them in the Viewer (Hotspots button) on the original model, then package again.")
    _ol.output("exhibit_dir", str(folder))
    if single:
        _ol.output("exhibit_html", str(single))
    if zpath:
        _ol.output("exhibit_zip", str(zpath))
    _ol.progress(1.0, f"Exhibit ready in {time.time() - t0:.0f}s")


def _is_splat_ply(path: Path) -> bool:
    try:
        head = path.open("rb").read(4096)
    except OSError:
        return False
    return b"f_dc_0" in head and b"opacity" in head


if __name__ == "__main__":
    main()
