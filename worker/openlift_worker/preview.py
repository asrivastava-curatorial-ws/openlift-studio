"""Viewer previews for formats a browser cannot draw: CAD (STEP/IGES/BREP) through OpenCascade in the
CAD tool's environment, and USD/USDZ/Blender/Collada/Alembic through Blender in its environment.

Each file is converted once to a .glb in ``<storage>/cache/previews``, keyed by its path, size and
modification time, so opening it again (or a job result) is instant and an edited file is redone.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from .envs import EnvManager
from .manifest import BackendManifest
from .paths import AppPaths
from .procs import error_lines, run_streaming

VERSION = "1"  # bump when the converters change, so old previews are redone
CONVERTERS: dict[str, tuple[str, str]] = {
    **{e: ("cad", "cad_preview") for e in (".step", ".stp", ".iges", ".igs", ".brep", ".brp")},
    # .dae, .fbx, .3mf and .vrm are drawn by the viewer itself (three.js), no tool needed
    **{e: ("blender", "blender_preview") for e in (".usdz", ".usd", ".usda", ".usdc", ".blend", ".abc")},
}


class PreviewError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class PreviewService:
    def __init__(self, paths: AppPaths, envs: EnvManager, manifests: dict[str, BackendManifest], adapters_dir: Path):
        self.paths = paths
        self.envs = envs
        self.manifests = manifests
        self.adapters_dir = Path(adapters_dir)
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    @staticmethod
    def needs_conversion(path: str | Path) -> bool:
        return Path(path).suffix.lower() in CONVERTERS

    def _lock_for(self, key: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())

    def convert(self, path: str) -> dict:
        """{"path": <glb>, "info": {...}, "cached": bool} for a file the viewer cannot draw directly."""
        p = Path(path or "")
        if not p.is_absolute():
            raise PreviewError(400, "absolute path required")
        conv = CONVERTERS.get(p.suffix.lower())
        if conv is None:
            raise PreviewError(400, f"{p.suffix or 'this'} files are shown directly; there is nothing to convert")
        if not p.is_file():
            raise PreviewError(404, f"{p} does not exist")
        backend, adapter = conv
        m = self.manifests.get(backend)
        if m is None:
            raise PreviewError(500, f"the {backend} tool is missing from this installation")
        st = p.stat()
        key = hashlib.sha1(f"{VERSION}|{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:24]
        out_dir = self.paths.cache / "previews"
        out = out_dir / f"{key}.glb"
        info_path = out_dir / f"{key}.json"
        with self._lock_for(key):
            if out.is_file() and out.stat().st_size > 0 and info_path.is_file():
                return {"path": str(out), "info": _read(info_path), "cached": True}
            state = self.envs.status(m).get("state")
            # an environment marked "update available" still converts files fine
            if state not in ("installed", "ready", "outdated") or not self.paths.env_python(m.id).exists():
                raise PreviewError(409, f"Showing {p.suffix.lower()} files needs “{m.title}”. "
                                        f"Install it in Engines, then open the file again.")
            out_dir.mkdir(parents=True, exist_ok=True)
            spec_path = out_dir / f"{key}.spec.json"
            spec_path.write_text(json.dumps({"input": str(p), "output": str(out), "info": str(info_path)}), "utf-8")
            tail: list[str] = []
            message: list[str] = []

            def on_line(line: str, cr: bool) -> None:
                if cr:
                    return
                if line.startswith("@@OL "):
                    try:
                        ev = json.loads(line[5:])
                    except ValueError:
                        return
                    if ev.get("type") == "error" and ev.get("message"):
                        message.append(str(ev["message"]))
                    return
                tail.append(line)
                del tail[:-40]

            cmd = [str(self.paths.env_python(m.id)), "-u", str(self.adapters_dir / f"{adapter}.py"), str(spec_path)]
            try:
                code = run_streaming(cmd, on_line=on_line, env=self.envs.runtime_env(m), timeout=900)
            finally:
                spec_path.unlink(missing_ok=True)
            # Blender can crash while shutting down after it saved the result: the files decide.
            if out.is_file() and out.stat().st_size > 0 and info_path.is_file():
                return {"path": str(out), "info": _read(info_path), "cached": False}
            out.unlink(missing_ok=True)
            why = (message[-1] if message else "") or next(iter(error_lines(tail)), "") or (tail[-1] if tail else "")
            raise PreviewError(422, f"Could not show {p.name}: {why or f'the converter exited with code {code}'}")

    def clear(self) -> int:
        """Delete all cached previews; returns how many files were removed."""
        d = self.paths.cache / "previews"
        n = 0
        if d.is_dir():
            for f in d.iterdir():
                if f.is_file():
                    f.unlink(missing_ok=True)
                    n += 1
        return n


def _read(p: Path) -> dict:
    try:
        return json.loads(p.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
