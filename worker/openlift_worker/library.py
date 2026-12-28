"""Asset library: every result of every job, plus files the user added, in one searchable place.

Job results stay where jobs put them (the job's folder); added files are copied into
``<storage>/library`` so they move with the storage folder. Favourites, tags and notes live in a small
SQLite database in the data folder, keyed by a stable id (job id + path inside the job, or the added
file's name), so they survive moving the storage folder. Thumbnails made by the viewer are kept in
``<storage>/cache/thumbs``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
import time
from pathlib import Path

from .paths import AppPaths

KINDS = {
    "image": {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".heic"},
    "video": {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"},
    "mesh": {".glb", ".gltf", ".obj", ".stl", ".fbx", ".dae", ".3mf", ".vrm", ".off", ".usdz", ".usd", ".usda",
             ".usdc", ".blend", ".abc"},
    "splat": {".splat", ".spz", ".ksplat", ".sog"},
    "cad": {".step", ".stp", ".iges", ".igs", ".brep", ".brp"},
    "code": {".py", ".json"},
    "audio": {".wav", ".mp3", ".flac", ".ogg", ".m4a"},
    "pointcloud": {".ply"},
    "motion": {".bvh"},
}
MAX_IMPORT = 20 * 1024**3


def kind_of(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    for k, exts in KINDS.items():
        if ext in exts:
            return k
    return "file"


class Library:
    def __init__(self, paths: AppPaths):
        self.paths = paths
        self._lock = threading.Lock()
        self._init_db()

    # ------------------------------------------------------------------ storage
    @property
    def db_path(self) -> Path:
        return self.paths.root / "library.sqlite"

    @property
    def files_dir(self) -> Path:
        return self.paths.storage / "library"

    @property
    def thumbs_dir(self) -> Path:
        return self.paths.cache / "thumbs"

    def _db(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=10)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        self.paths.root.mkdir(parents=True, exist_ok=True)
        with self._lock, self._db() as con:
            con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, favourite INTEGER NOT NULL DEFAULT 0, "
                        "tags TEXT NOT NULL DEFAULT '', note TEXT NOT NULL DEFAULT '', updated REAL)")
            con.execute("CREATE TABLE IF NOT EXISTS added (name TEXT PRIMARY KEY, label TEXT, original TEXT, "
                        "added REAL, size INTEGER)")
            con.execute("CREATE TABLE IF NOT EXISTS annotations (path TEXT PRIMARY KEY, data TEXT NOT NULL, updated REAL)")

    # -------------------------------------------------------------------- keys
    @staticmethod
    def job_key(job_id: str, job_dir: str, path: str) -> str:
        try:
            rel = Path(path).resolve().relative_to(Path(job_dir).resolve()).as_posix()
        except (ValueError, OSError):
            rel = Path(path).name
        return f"job:{job_id}:{rel}"

    @staticmethod
    def thumb_name(key: str) -> str:
        return hashlib.sha1(key.encode()).hexdigest()[:20] + ".png"

    # -------------------------------------------------------------------- list
    def list(self, jobs: list[dict]) -> list[dict]:
        with self._lock, self._db() as con:
            meta = {r["key"]: dict(r) for r in con.execute("SELECT * FROM meta")}
            added = [dict(r) for r in con.execute("SELECT * FROM added")]
        out: list[dict] = []
        for j in jobs:
            if j.get("kind") != "pipeline":
                continue
            for a in j.get("artifacts") or []:
                path = a.get("path") or ""
                if a.get("kind") in ("folder", "storyboard") or not path:
                    continue
                key = self.job_key(j["id"], j.get("job_dir") or "", path)
                ak = a.get("kind")
                kind = ak if ak and ak not in ("file", "other") else kind_of(path)
                out.append(self._entry(key, path, kind, a.get("label") or Path(path).name,
                                       j.get("ended") or j.get("created") or 0, meta.get(key), source={
                                           "type": "job", "job_id": j["id"], "job_title": j.get("title"),
                                           "pipeline": j.get("pipeline"), "status": j.get("status")},
                                       up=a.get("up"), more={k: a[k] for k in ("inside", "before", "animated") if a.get(k)}))
        for r in added:
            path = str(self.files_dir / r["name"])
            key = f"added:{r['name']}"
            out.append(self._entry(key, path, kind_of(path), r.get("label") or r["name"], r.get("added") or 0,
                                   meta.get(key), source={"type": "added", "original": r.get("original")}))
        out.sort(key=lambda e: e["created"], reverse=True)
        return out

    def _entry(self, key: str, path: str, kind: str, label: str, created: float, meta: dict | None,
               source: dict, up: str | None = None, more: dict | None = None) -> dict:
        p = Path(path)
        try:
            st = p.stat()
            exists, size = p.is_file(), st.st_size
        except OSError:
            exists, size = False, None
        thumb = self.thumbs_dir / self.thumb_name(key)
        m = meta or {}
        return {"key": key, "path": path, "name": p.name, "ext": p.suffix.lower(), "kind": kind, "label": label,
                "created": created, "exists": exists, "size": size, "favourite": bool(m.get("favourite")),
                "tags": [t for t in (m.get("tags") or "").split(",") if t], "note": m.get("note") or "",
                "thumb": str(thumb) if thumb.is_file() else None, "source": source, "up": up, **(more or {})}

    # -------------------------------------------------------------------- edit
    def set_meta(self, key: str, favourite: bool | None = None, tags: list[str] | None = None,
                 note: str | None = None) -> dict:
        if not key or len(key) > 1000:
            raise ValueError("invalid key")
        with self._lock, self._db() as con:
            row = con.execute("SELECT * FROM meta WHERE key = ?", (key,)).fetchone()
            cur = dict(row) if row else {"favourite": 0, "tags": "", "note": ""}
            if favourite is not None:
                cur["favourite"] = 1 if favourite else 0
            if tags is not None:
                clean = []
                for t in tags:
                    t = " ".join(str(t).replace(",", " ").split())[:40]
                    if t and t.lower() not in {c.lower() for c in clean}:
                        clean.append(t)
                cur["tags"] = ",".join(clean[:30])
            if note is not None:
                cur["note"] = str(note)[:2000]
            con.execute("INSERT INTO meta (key, favourite, tags, note, updated) VALUES (?, ?, ?, ?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET favourite = excluded.favourite, tags = excluded.tags, "
                        "note = excluded.note, updated = excluded.updated",
                        (key, cur["favourite"], cur["tags"], cur["note"], time.time()))
        return {"key": key, "favourite": bool(cur["favourite"]), "tags": [t for t in cur["tags"].split(",") if t],
                "note": cur["note"]}

    def add_files(self, sources: list[str]) -> list[str]:
        """Copy (or hard-link) files into the library folder; returns the stored names."""
        self.files_dir.mkdir(parents=True, exist_ok=True)
        names = []
        for src in sources:
            sp = Path(src).expanduser()
            if not sp.is_absolute() or not sp.is_file():
                raise ValueError(f"{src} is not a file")
            if sp.stat().st_size > MAX_IMPORT:
                raise ValueError(f"{sp.name} is larger than 20 GB")
            name = sp.name
            stem, ext = sp.stem, sp.suffix
            n = 1
            while (self.files_dir / name).exists():
                n += 1
                name = f"{stem} ({n}){ext}"
            dst = self.files_dir / name
            try:
                dst.hardlink_to(sp)
            except OSError:
                shutil.copy2(sp, dst)
            with self._lock, self._db() as con:
                con.execute("INSERT OR REPLACE INTO added (name, label, original, added, size) VALUES (?, ?, ?, ?, ?)",
                            (name, sp.name, str(sp), time.time(), dst.stat().st_size))
            names.append(name)
        return names

    def remove_added(self, name: str) -> None:
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            raise ValueError("invalid name")
        (self.files_dir / name).unlink(missing_ok=True)
        with self._lock, self._db() as con:
            con.execute("DELETE FROM added WHERE name = ?", (name,))
            con.execute("DELETE FROM meta WHERE key = ?", (f"added:{name}",))
        (self.thumbs_dir / self.thumb_name(f"added:{name}")).unlink(missing_ok=True)

    def key_for_path(self, path: str, jobs: list[dict]) -> str | None:
        """The library key of a file: a job result (by the job folder it is in) or an added file."""
        try:
            p = Path(path).resolve()
        except OSError:
            return None
        for j in jobs:
            jd = j.get("job_dir")
            if j.get("kind") == "pipeline" and jd:
                try:
                    p.relative_to(Path(jd).resolve())
                except (ValueError, OSError):
                    continue
                return self.job_key(j["id"], jd, str(p))
        try:
            rel = p.relative_to(self.files_dir.resolve())
            return f"added:{rel.as_posix()}" if "/" not in rel.as_posix() else None
        except (ValueError, OSError):
            return None

    def has_thumb(self, key: str) -> bool:
        return (self.thumbs_dir / self.thumb_name(key)).is_file()

    def save_thumb(self, key: str, png_base64: str) -> str:
        data = base64.b64decode(png_base64.split(",", 1)[-1], validate=False)
        if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) > 4 * 1024 * 1024:
            raise ValueError("a PNG image up to 4 MB is required")
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        dst = self.thumbs_dir / self.thumb_name(key)
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(dst)
        return str(dst)

    # -------------------------------------------------------------------- annotations
    # Hotspots, measurements, scale and up axis a user set in the Viewer for one file. Coordinates are the
    # file's own (before any up-axis rotation), so tools that keep the coordinates can use them directly.
    @staticmethod
    def _norm(path: str) -> str:
        return os.path.normpath(os.path.abspath(str(path)))

    def get_annotations(self, path: str) -> dict:
        with self._lock, self._db() as con:
            row = con.execute("SELECT data FROM annotations WHERE path = ?", (self._norm(path),)).fetchone()
        try:
            return json.loads(row[0]) if row else {}
        except ValueError:
            return {}

    def annotations_for(self, paths: list[str]) -> dict:
        out = {}
        for p in paths:
            a = self.get_annotations(p)
            if a:
                out[str(p)] = a
        return out

    def set_annotations(self, path: str, data: dict) -> dict:
        clean = clean_annotations(data)
        text = json.dumps(clean, ensure_ascii=False)
        if len(text) > 1_000_000:
            raise ValueError("Too many annotations for one file (limit 1 MB).")
        with self._lock, self._db() as con:
            if clean.get("hotspots") or clean.get("measurements") or clean.get("scale_mm_per_unit") or clean.get("up") \
                    or clean.get("home_view"):
                con.execute("INSERT INTO annotations (path, data, updated) VALUES (?, ?, ?) ON CONFLICT(path) DO UPDATE "
                            "SET data = excluded.data, updated = excluded.updated", (self._norm(path), text, time.time()))
            else:
                con.execute("DELETE FROM annotations WHERE path = ?", (self._norm(path),))
        return clean


LANGS = ("en", "hi", "kn")
UPS = ("+Y", "-Y", "+Z", "-Z")


def _vec(v, n=3) -> list[float] | None:
    try:
        out = [float(x) for x in v]
    except (TypeError, ValueError):
        return None
    if len(out) != n or not all(abs(x) < 1e12 for x in out):
        return None
    return out


def _texts(d, limit: int) -> dict:
    if not isinstance(d, dict):
        return {}
    return {k: str(v)[:limit] for k, v in d.items() if k in LANGS and v is not None and str(v).strip()}


def clean_annotations(data: dict) -> dict:
    """Validate what the Viewer sends: known fields only, sane sizes, numbers where numbers belong."""
    if not isinstance(data, dict):
        raise ValueError("annotations must be an object")
    out: dict = {"version": 1}
    if data.get("up") in UPS:
        out["up"] = data["up"]
    try:
        sc = float(data.get("scale_mm_per_unit") or 0)
        if 0 < sc < 1e9:
            out["scale_mm_per_unit"] = sc
    except (TypeError, ValueError):
        pass
    hv = data.get("home_view")
    if isinstance(hv, dict) and _vec(hv.get("position")) and _vec(hv.get("target")):
        out["home_view"] = {"position": _vec(hv["position"]), "target": _vec(hv["target"])}
    spots = []
    for i, h in enumerate((data.get("hotspots") or [])[:200]):
        if not isinstance(h, dict) or not _vec(h.get("position")):
            continue
        hid = re.sub(r"[^A-Za-z0-9_-]", "", str(h.get("id") or ""))[:24] or f"h{i + 1}"
        spot = {"id": hid, "position": _vec(h["position"]), "normal": _vec(h.get("normal")) if h.get("normal") else None,
                "title": _texts(h.get("title"), 200), "text": _texts(h.get("text"), 4000), "view": None, "audio": {}}
        v = h.get("view")
        if isinstance(v, dict) and _vec(v.get("position")) and _vec(v.get("target")):
            spot["view"] = {"position": _vec(v["position"]), "target": _vec(v["target"])}
        for lg, ap in (h.get("audio") or {}).items():
            if lg in LANGS and ap and len(str(ap)) < 1000:
                spot["audio"][lg] = str(ap)
        spots.append(spot)
    if spots:
        out["hotspots"] = spots
    ms = []
    for m in (data.get("measurements") or [])[:50]:
        if isinstance(m, dict) and _vec(m.get("a")) and _vec(m.get("b")):
            ms.append({"a": _vec(m["a"]), "b": _vec(m["b"]), "label": str(m.get("label") or "")[:80]})
    if ms:
        out["measurements"] = ms
    return out

