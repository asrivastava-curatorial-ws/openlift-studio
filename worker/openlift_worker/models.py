"""One-time model weight downloads (Hugging Face snapshots or backend prefetch scripts)."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path

from .envs import EnvManager, InstallError, Reporter
from .manifest import BackendManifest, ModelSpec
from .paths import AppPaths
from .procs import ProcessFailed, run_streaming
from .settings import SettingsStore


class ModelError(Exception):
    def __init__(self, message: str, code: str = "error"):
        super().__init__(message)
        self.code = code


COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def ensure_hf_ref(snapshot: str | Path, revision: str, update: bool = False) -> bool:
    """Write ``refs/<revision>`` (e.g. refs/main) for a snapshot in the Hugging Face cache.

    Downloads pin the exact commit, and huggingface_hub writes no ref for a commit download. Code that
    then loads by repo id (``from_pretrained("org/name")`` with HF_HUB_OFFLINE=1, as UniRig does for its
    checkpoints and TRELLIS.2 for DINOv3) looks up refs/main and finds nothing. With ``update`` the ref is
    moved to this snapshot; otherwise only a missing or dangling ref is written. Returns True if written.
    """
    if not revision or COMMIT_RE.match(revision):
        return False
    snap = Path(snapshot)
    if snap.parent.name != "snapshots" or not snap.is_dir():
        return False
    ref = snap.parent.parent / "refs" / revision
    try:
        current = ref.read_text("utf-8").strip() if ref.is_file() else ""
    except OSError:
        current = ""
    if current == snap.name or (current and not update and (snap.parent / current).is_dir()):
        return False
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(snap.name, "utf-8")
    return True


class ModelManager:
    def __init__(self, paths: AppPaths, store: SettingsStore, envs: EnvManager, adapters_dir: Path):
        self.paths = paths
        self.store = store
        self.envs = envs
        self.adapters_dir = adapters_dir
        self._lock = threading.Lock()
        self._state = self._load()

    @property
    def _state_file(self) -> Path:
        return self.paths.models / "state.json"

    def reload(self) -> None:
        """Re-read the download records (after the storage folder changed)."""
        with self._lock:
            self._state = self._load()

    def _load(self) -> dict:
        if self._state_file.exists():
            try:
                return json.loads(self._state_file.read_text("utf-8"))
            except Exception:
                return {}
        return {}

    def _save(self) -> None:
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._state, indent=2), "utf-8")
        os.replace(tmp, self._state_file)

    @staticmethod
    def key(backend: str, model: str) -> str:
        return f"{backend}/{model}"

    def status(self, m: BackendManifest, spec: ModelSpec) -> dict:
        rec = self._state.get(self.key(m.id, spec.id))
        if rec and rec.get("status") == "ready":
            p = rec.get("path")
            if spec.kind == "hf" and p and not Path(p).exists():
                return {"state": "missing", "reason": "cache folder was deleted"}
            return {"state": "ready", "completed_at": rec.get("completed_at"), "bytes": rec.get("bytes"),
                    "commit": rec.get("commit")}
        return {"state": "missing"}

    def repair_refs(self, manifests: dict[str, BackendManifest]) -> int:
        """Give every downloaded Hugging Face model its refs/<revision> (see ensure_hf_ref), so weights
        downloaded by older versions load offline by repo id without being downloaded again."""
        fixed = 0
        for m in manifests.values():
            for spec in m.models:
                rec = self._state.get(self.key(m.id, spec.id)) or {}
                if spec.kind == "hf" and rec.get("status") == "ready" and rec.get("path"):
                    try:
                        fixed += ensure_hf_ref(rec["path"], spec.revision)
                    except OSError:
                        pass
        return fixed

    def snapshot_path(self, backend: str, model: str) -> str | None:
        rec = self._state.get(self.key(backend, model))
        return rec.get("path") if rec else None

    def ready_map(self, m: BackendManifest) -> dict[str, bool]:
        return {spec.id: self.status(m, spec)["state"] == "ready" for spec in m.models}

    # ------------------------------------------------------------ download
    def download(self, m: BackendManifest, spec: ModelSpec, rep: Reporter) -> dict:
        if spec.kind == "hf":
            rec = self._download_hf(m, spec, rep)
        else:
            rec = self._download_adapter(m, spec, rep)
        with self._lock:
            self._state[self.key(m.id, spec.id)] = rec
            self._save()
        return rec

    def _download_hf(self, m: BackendManifest, spec: ModelSpec, rep: Reporter) -> dict:
        s = self.store.settings
        args = {"repo": spec.repo, "revision": spec.revision, "allow_patterns": spec.allow_patterns,
                "cache_dir": str(self.paths.hf_hub_cache), "endpoint": s.hf_endpoint or None}
        env = dict(os.environ)
        env["HF_HOME"] = str(self.paths.hf_home)
        env["HF_HUB_CACHE"] = str(self.paths.hf_hub_cache)
        env["PYTHONUNBUFFERED"] = "1"
        env.pop("HF_HUB_OFFLINE", None)
        token = self.store.hf_token
        if token:
            env["HF_TOKEN"] = token
        if s.hf_endpoint:
            env["HF_ENDPOINT"] = s.hf_endpoint
        result: dict = {}
        error: dict = {}

        def on_line(line: str, cr: bool) -> None:
            if not line.startswith("@@OL "):
                if not cr:
                    rep.log(line)
                return
            try:
                ev = json.loads(line[5:])
            except ValueError:
                return
            t = ev.get("type")
            if t == "meta":
                gb = ev["total_bytes"] / 1024**3
                rep.log(f"{spec.repo}: {ev['files']} files, {gb:.2f} GB (commit {str(ev['commit'])[:10]})")
                rep.progress(0.0, f"{spec.title}: 0 / {gb:.2f} GB")
            elif t == "progress":
                tot = ev.get("total_bytes") or 0
                done = ev.get("done_bytes") or 0
                if tot:
                    rep.progress(min(done / tot, 0.999), f"{spec.title}: {done / 1024**3:.2f} / {tot / 1024**3:.2f} GB")
            elif t == "done":
                result.update(ev)
            elif t == "error":
                error.update(ev)
                rep.log("ERROR: " + ev.get("message", ""))

        cmd = [sys.executable, "-m", "openlift_worker.hfget", json.dumps(args)]
        code = run_streaming(cmd, on_line=on_line, env=env, cancel_event=rep.cancelled)
        if code != 0 or not result:
            raise ModelError(error.get("message") or f"download of {spec.repo} failed (exit {code})",
                             code=error.get("code", "error"))
        rep.progress(1.0, f"{spec.title}: done")
        ensure_hf_ref(result["path"], spec.revision, update=True)
        return {"status": "ready", "kind": "hf", "repo": spec.repo, "path": result["path"],
                "commit": result.get("commit"), "bytes": result.get("total_bytes"), "completed_at": time.time()}

    def _download_adapter(self, m: BackendManifest, spec: ModelSpec, rep: Reporter) -> dict:
        if not self.envs.is_ready(m):
            raise ModelError(f"Install the {m.title} environment first; it downloads these weights itself.", code="env")
        spec_file = self.paths.cache / f"prefetch-{m.id}-{spec.id}.json"
        spec_file.write_text(json.dumps({"args": spec.adapter_args, "model_id": spec.id}), "utf-8")
        env = self.envs.runtime_env(m, offline=False)
        if self.store.hf_token:
            env["HF_TOKEN"] = self.store.hf_token
        err: list[str] = []

        def on_line(line: str, cr: bool) -> None:
            if line.startswith("@@OL "):
                try:
                    ev = json.loads(line[5:])
                except ValueError:
                    return
                if ev.get("type") == "progress":
                    rep.progress(float(ev.get("fraction", 0.0)), ev.get("message") or spec.title)
                elif ev.get("type") == "error":
                    err.append(ev.get("message", ""))
                elif ev.get("type") == "log":
                    rep.log(ev.get("message", ""))
                return
            if not cr:
                rep.log(line)

        cmd = [str(self.paths.env_python(m.id)), "-u", str(self.adapters_dir / f"{spec.adapter}.py"), str(spec_file)]
        code = run_streaming(cmd, on_line=on_line, env=env, cancel_event=rep.cancelled,
                             cwd=str(self.paths.backend_src(m.id)))
        if code != 0:
            raise ModelError(err[-1] if err else f"prefetch {spec.id} failed (exit {code})")
        return {"status": "ready", "kind": "adapter", "path": str(self.paths.models), "completed_at": time.time(),
                "bytes": int(spec.size_gb * 1024**3)}

    def remove(self, m: BackendManifest, spec: ModelSpec) -> None:
        rec = self._state.pop(self.key(m.id, spec.id), None)
        with self._lock:
            self._save()
        if spec.kind == "hf" and spec.repo:
            still_used = any(v.get("repo") == spec.repo for v in self._state.values())
            folder = self.paths.hf_hub_cache / f"models--{spec.repo.replace('/', '--')}"
            if not still_used and folder.exists():
                shutil.rmtree(folder, ignore_errors=True)
        return None

    def forget_backend(self, m: BackendManifest) -> None:
        """Forget adapter-prefetched weights when a backend env is removed."""
        changed = False
        for spec in m.models:
            if spec.kind == "adapter" and self._state.pop(self.key(m.id, spec.id), None):
                changed = True
        if changed:
            with self._lock:
                self._save()
