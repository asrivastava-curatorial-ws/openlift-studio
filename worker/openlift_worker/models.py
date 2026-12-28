"""One-time model weight downloads (Hugging Face snapshots or backend prefetch scripts)."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path

from .envs import EnvManager, Reporter
from .manifest import BackendManifest, ModelSpec
from .paths import AppPaths
from .procs import Cancelled, run_streaming
from .settings import SettingsStore
from . import system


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
            if spec.kind in ("hf", "url") and p and not Path(p).exists():
                return {"state": "missing", "reason": "cache folder was deleted"}
            return {"state": "ready", "completed_at": rec.get("completed_at"), "bytes": rec.get("bytes"),
                    "commit": rec.get("commit"), **({"shared_with": rec["shared_with"]} if rec.get("shared_with") else {})}
        if self._adopt(m, spec):
            return self.status(m, spec)
        return {"state": "missing"}

    def _adopt(self, m: BackendManifest, spec: ModelSpec) -> bool:
        """Weights another engine has downloaded already (same repository, commit and files) are used as they are:
        TRELLIS.2's image encoder serves Pixal3D too, without a second download."""
        if spec.kind == "url" and spec.sha256:
            for key, rec in list(self._state.items()):
                if rec.get("status") == "ready" and rec.get("sha256") == spec.sha256 and rec.get("path") and Path(rec["path"]).exists() \
                        and key != self.key(m.id, spec.id):
                    with self._lock:
                        self._state[self.key(m.id, spec.id)] = {**rec, "shared_with": key}
                        self._save()
                    return True
            return False
        if spec.kind != "hf" or not spec.repo or self.source(m, spec)["custom"]:
            return False
        for key, rec in list(self._state.items()):
            if rec.get("status") != "ready" or rec.get("repo") != spec.repo or not rec.get("path") or key == self.key(m.id, spec.id):
                continue
            snap = Path(rec["path"])
            if not snap.is_dir() or rec.get("source"):
                continue
            rev = spec.revision or "main"
            if COMMIT_RE.match(rev):
                if snap.name != rev:
                    continue
            else:
                try:
                    if (snap.parent.parent / "refs" / rev).read_text("utf-8").strip() != snap.name:
                        continue
                except OSError:
                    continue
            have = [rel for rel, _ in _snapshot_files(snap)]
            if not spec.allow_patterns or not all(any(_matches(rel, [p]) for rel in have) for p in spec.allow_patterns):
                continue
            with self._lock:
                self._state[self.key(m.id, spec.id)] = {**rec, "shared_with": key}
                self._save()
            return True
        return False

    def repair_refs(self, manifests: dict[str, BackendManifest]) -> int:
        """Give every downloaded Hugging Face model its refs/<revision> (see ensure_hf_ref), so weights
        downloaded by older versions load offline by repo id without being downloaded again."""
        fixed = 0
        for m in manifests.values():
            for spec in m.models:
                rec = self._state.get(self.key(m.id, spec.id)) or {}
                if spec.kind == "hf" and rec.get("status") == "ready" and rec.get("path"):
                    src_rev = (rec.get("source") or {}).get("revision") or spec.revision
                    try:
                        fixed += ensure_hf_ref(rec["path"], src_rev)
                        if rec.get("alias_path"):
                            fixed += ensure_hf_ref(rec["alias_path"], spec.revision)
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
        elif spec.kind == "url":
            rec = self._download_url(m, spec, rep)
        else:
            rec = self._download_adapter(m, spec, rep)
        with self._lock:
            old = self._state.get(self.key(m.id, spec.id)) or {}
            self._state[self.key(m.id, spec.id)] = rec
            self._save()
        if spec.kind == "hf":  # e.g. downloaded again from another source: drop what nothing uses now
            self._drop_unused_snapshots([old.get("path"), old.get("alias_path")])
        return rec

    def source(self, m: BackendManifest, spec: ModelSpec) -> dict:
        """Where this model downloads from: the tool's own repo, or what the user set in Engines → Source…"""
        s = self.store.settings
        o = s.model_sources.get(self.key(m.id, spec.id))
        custom = bool(o and o.is_set())
        return {"repo": (o.repo if custom and o.repo else spec.repo) or "",
                "revision": (o.revision if custom and o.revision else spec.revision) or "main",
                "endpoint": (o.endpoint if custom and o.endpoint else s.hf_endpoint) or "",
                "custom": custom}

    def _download_hf(self, m: BackendManifest, spec: ModelSpec, rep: Reporter) -> dict:
        src = self.source(m, spec)
        old_alias = (self._state.get(self.key(m.id, spec.id)) or {}).get("alias_path")
        if old_alias and src["repo"] == spec.repo and Path(old_alias).name == spec.revision:
            # links to a mirror sit where the original's pinned commit downloads to: clear them first
            shutil.rmtree(old_alias, ignore_errors=True)
        if src["custom"]:
            where = src["repo"] + (f"@{src['revision']}" if src["revision"] != spec.revision else "")
            rep.log(f"{spec.title}: using the source set in Engines → Source…: {where}"
                    + (f" from {src['endpoint']}" if src["endpoint"] else ""))
        args = {"repo": src["repo"], "revision": src["revision"], "allow_patterns": spec.allow_patterns,
                "ignore_patterns": spec.ignore_patterns, "cache_dir": str(self.paths.hf_hub_cache), "endpoint": src["endpoint"] or None}
        env, _ = system.clean_env()  # no conda/venv PYTHONPATH etc. in the download helper
        env["HF_HOME"] = str(self.paths.hf_home)
        env["HF_HUB_CACHE"] = str(self.paths.hf_hub_cache)
        env["PYTHONUNBUFFERED"] = "1"
        env.pop("HF_HUB_OFFLINE", None)
        token = self.store.hf_token
        if token:
            env["HF_TOKEN"] = token
        if src["endpoint"]:
            env["HF_ENDPOINT"] = src["endpoint"]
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
                rep.log(f"{src['repo']}: {ev['files']} files, {gb:.2f} GB (commit {str(ev['commit'])[:10]})")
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

        # Put the package folder on sys.path explicitly: the desktop app starts the worker with
        # ``python -I`` and an injected sys.path, so ``-m openlift_worker.hfget`` found nothing there
        # (1.1.4 bug: every download from the app failed; only source checkouts, where the package
        # is installed, worked).
        pkg_root = str(Path(__file__).resolve().parent.parent)
        cmd = [sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv.pop(1)); "
               "from openlift_worker.hfget import main; sys.exit(main())", pkg_root, json.dumps(args)]
        code = run_streaming(cmd, on_line=on_line, env=env, cancel_event=rep.cancelled)
        if code != 0 or not result:
            msg = error.get("message") or f"download of {src['repo']} failed (exit {code})"
            if error.get("code") in ("not_found", "http", "network"):
                msg += (" If the files have moved, set another repository or mirror in Engines → Source…, "
                        "or download them yourself and use “Use files from a folder…” there.")
            raise ModelError(msg, code=error.get("code", "error"))
        rep.progress(1.0, f"{spec.title}: done")
        ensure_hf_ref(result["path"], src["revision"], update=True)
        rec = {"status": "ready", "kind": "hf", "repo": src["repo"], "path": result["path"],
               "commit": result.get("commit"), "bytes": result.get("total_bytes"), "completed_at": time.time()}
        if src["custom"]:
            rec["source"] = {k: src[k] for k in ("repo", "revision", "endpoint")}
        if spec.repo and src["repo"] != spec.repo:
            # Code inside the tools loads some weights by the original repo id (offline): make the
            # downloaded files appear under that id too.
            rec["alias_path"] = str(self._alias(spec, Path(result["path"])))
            rep.log(f"{spec.title}: also available as {spec.repo}")
        elif src["revision"] != spec.revision:
            ensure_hf_ref(result["path"], spec.revision, update=True)
        return rec

    # ------------------------------------------------------------ other sources
    def _repo_folder(self, repo: str) -> Path:
        return self.paths.hf_hub_cache / f"models--{repo.replace('/', '--')}"

    def _alias(self, spec: ModelSpec, src_snap: Path) -> Path:
        """Mirror a snapshot downloaded from another repo into the cache folder of ``spec.repo``, as links
        (relative symlinks, else hard links, else copies), and point refs/<revision> at it."""
        rev = spec.revision or "main"
        # Not the mirror's commit: a duplicated repo keeps the original's commit ids, and a later download
        # from the original would then find this folder of links "already downloaded".
        name = rev if COMMIT_RE.match(rev) else hashlib.sha1(f"openlift-alias|{src_snap}".encode()).hexdigest()
        dst = self._repo_folder(spec.repo) / "snapshots" / name
        if dst.resolve() != src_snap.resolve():
            for rel, real in _snapshot_files(src_snap):
                _place(real, dst / rel, prefer_symlink=True)
        ensure_hf_ref(dst, rev, update=True)
        return dst

    def import_folder(self, m: BackendManifest, spec: ModelSpec, folder: str | Path) -> dict:
        """Use weights the user downloaded themselves. ``folder`` holds the repository's files in its own
        layout (a git clone, a ``huggingface-cli download --local-dir`` folder, a browser download put
        in the right sub-folders) or is a Hugging Face cache folder (models--owner--name). The matching
        files are hard-linked (else copied) into the cache, so the folder can be deleted afterwards."""
        if spec.kind != "hf" or not spec.repo:
            raise ModelError(f"{spec.title} is fetched by {m.title} itself; it cannot be imported from a folder.")
        root = Path(folder).expanduser()
        if not root.is_dir():
            raise ModelError(f"{root} is not a folder")
        root = _cache_snapshot(root) or root
        patterns = spec.allow_patterns or None
        picked: list[tuple[str, Path]] = []
        for rel, real in _snapshot_files(root):
            if rel.split("/")[0].startswith(".") or not _matches(rel, patterns):
                continue
            picked.append((rel, real))
        if not picked:
            want = ", ".join(patterns) if patterns else "the repository files"
            raise ModelError(f"No files for {spec.title} were found in {root}. Expected {want}, "
                             "in the same sub-folders as on Hugging Face.")
        for rel, real in picked:
            if _is_lfs_pointer(real):
                raise ModelError(f"{rel} is a Git LFS pointer, not the real file. Run “git lfs pull” in "
                                 f"{root}, or download that file from the repository's web page.")
        unmatched = [p for p in (patterns or []) if not any(_matches(rel, [p]) for rel, _ in picked)]
        rev = spec.revision or "main"
        digest = hashlib.sha1(f"import|{root}|{time.time_ns()}".encode())
        for rel, real in sorted(picked):
            digest.update(f"{rel}|{real.stat().st_size}".encode())
        name = rev if COMMIT_RE.match(rev) else digest.hexdigest()
        dst = self._repo_folder(spec.repo) / "snapshots" / name
        total = 0
        try:
            for rel, real in picked:
                _place(real, dst / rel, prefer_symlink=False)
                total += real.stat().st_size
        except OSError as e:
            if not COMMIT_RE.match(rev):
                shutil.rmtree(dst, ignore_errors=True)
            raise ModelError(f"Could not copy the files into the model cache: {e}")
        ensure_hf_ref(dst, rev, update=True)
        rec = {"status": "ready", "kind": "hf", "repo": spec.repo, "path": str(dst), "commit": name,
               "bytes": total, "completed_at": time.time(), "source": {"folder": str(Path(folder).expanduser())}}
        with self._lock:
            old = self._state.get(self.key(m.id, spec.id)) or {}
            self._state[self.key(m.id, spec.id)] = rec
            self._save()
        self._drop_unused_snapshots([old.get("path"), old.get("alias_path")])
        return {**rec, "files": len(picked), "unmatched": unmatched}

    def _download_url(self, m: BackendManifest, spec: ModelSpec, rep: Reporter) -> dict:
        """One file from a project's own release page, kept only if its SHA-256 is the expected one."""
        import ssl
        import urllib.error
        import urllib.request

        folder = self.paths.models / "files" / m.id / spec.id
        name = spec.filename or Path(spec.url or "").name
        dst, tmp = folder / name, folder / (name + ".part")
        folder.mkdir(parents=True, exist_ok=True)
        rep.log(f"{spec.title}: {spec.url}")
        cafile = os.environ.get("SSL_CERT_FILE")
        if not cafile:
            try:
                import certifi
                cafile = certifi.where()
            except ImportError:
                cafile = None
        digest, done = hashlib.sha256(), 0
        try:
            req = urllib.request.Request(spec.url, headers={"User-Agent": "OpenLift-Studio"})
            with urllib.request.urlopen(req, timeout=60, context=ssl.create_default_context(cafile=cafile)) as r, \
                    open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0) or int(spec.size_gb * 1024**3)
                while True:
                    if rep.cancelled.is_set():
                        raise Cancelled()
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    rep.progress(min(done / total, 0.999) if total else 0.5,
                                 f"{spec.title}: {done / 1024**2:.0f} / {total / 1024**2:.0f} MB")
            if spec.sha256 and digest.hexdigest() != spec.sha256:
                raise ModelError(f"{spec.title}: the downloaded file is not the expected one (its checksum differs). Try again later.")
            os.replace(tmp, dst)
        except (urllib.error.URLError, OSError) as e:
            raise ModelError(f"{spec.title}: could not download {spec.url} ({getattr(e, 'reason', e)}).", code="network") from None
        finally:
            tmp.unlink(missing_ok=True)
        return {"status": "ready", "kind": "url", "repo": spec.url, "path": str(folder), "commit": digest.hexdigest()[:12],
                "sha256": digest.hexdigest(), "bytes": done, "completed_at": time.time()}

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
        with self._lock:
            rec = self._state.pop(self.key(m.id, spec.id), None) or {}
            self._save()
        if spec.kind == "url" and rec.get("path") and not any(v.get("path") == rec["path"] for v in self._state.values()):
            shutil.rmtree(rec["path"], ignore_errors=True)
        if spec.kind != "hf":
            return None

        def used(repo: str) -> bool:
            return any(v.get("repo") == repo or _alias_repo(v) == repo for v in self._state.values())

        for repo in {r for r in (rec.get("repo"), spec.repo) if r}:
            folder = self._repo_folder(repo)
            if not used(repo) and folder.exists():
                shutil.rmtree(folder, ignore_errors=True)
        self._drop_unused_snapshots([rec.get("alias_path"), rec.get("path")])
        return None

    def _drop_unused_snapshots(self, snapshots: list) -> None:
        """Delete snapshot folders no download record uses any more, and refs that point at them."""
        for p in snapshots:
            if not p:
                continue
            snap = Path(p)
            if snap.parent.name != "snapshots" or not snap.is_dir() or snap.is_symlink():
                continue
            if any(v.get("path") == str(snap) or v.get("alias_path") == str(snap) for v in self._state.values()):
                continue
            shutil.rmtree(snap, ignore_errors=True)
            try:
                if not any(snap.parent.iterdir()):  # nothing left of this repo: free its blobs too
                    shutil.rmtree(snap.parent.parent, ignore_errors=True)
                    continue
            except OSError:
                continue
            refs = snap.parent.parent / "refs"
            for ref in (refs.rglob("*") if refs.is_dir() else []):
                try:
                    if ref.is_file() and ref.read_text("utf-8").strip() == snap.name:
                        ref.unlink()
                except OSError:
                    pass

    def forget_backend(self, m: BackendManifest) -> None:
        """Forget adapter-prefetched weights when a backend env is removed."""
        changed = False
        for spec in m.models:
            if spec.kind == "adapter" and self._state.pop(self.key(m.id, spec.id), None):
                changed = True
        if changed:
            with self._lock:
                self._save()


# ---------------------------------------------------------------- helpers for other sources
def _alias_repo(rec: dict) -> str | None:
    """owner/name of the cache folder an alias snapshot lives in (…/models--owner--name/snapshots/x)."""
    a = rec.get("alias_path")
    if not a:
        return None
    folder = Path(a).parent.parent.name
    return folder[len("models--"):].replace("--", "/", 1) if folder.startswith("models--") else None


def _matches(rel: str, patterns: list[str] | None) -> bool:
    """huggingface_hub's allow_patterns rule: fnmatch, and a pattern ending in "/" means everything in it."""
    if not patterns:
        return True
    return any(fnmatch.fnmatch(rel, p + "*" if p.endswith("/") else p) for p in patterns)


def _snapshot_files(root: Path):
    """(relative posix path, real file) for every file under root, following file symlinks (a Hugging
    Face snapshot links to ../../blobs) but not directory symlinks."""
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in (".git", "__pycache__"))
        for fn in sorted(filenames):
            f = Path(dirpath) / fn
            real = Path(os.path.realpath(f))
            if real.is_file():
                yield f.relative_to(root).as_posix(), real


def _cache_snapshot(folder: Path) -> Path | None:
    """If ``folder`` is a Hugging Face cache folder (models--owner--name), the snapshot to use."""
    snaps = folder / "snapshots"
    if not snaps.is_dir():
        return None
    try:
        ref = (folder / "refs" / "main").read_text("utf-8").strip()
        if (snaps / ref).is_dir():
            return snaps / ref
    except OSError:
        pass
    dirs = [d for d in snaps.iterdir() if d.is_dir()]
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else None


def _is_lfs_pointer(f: Path) -> bool:
    try:
        if f.stat().st_size > 1024:
            return False
        with open(f, "rb") as fh:
            return fh.read(64).startswith(b"version https://git-lfs.github.com/spec/")
    except OSError:
        return False


def _place(real: Path, dst: Path, prefer_symlink: bool) -> None:
    """Put ``real`` at ``dst``: a relative symlink (when preferred), else a hard link, else a copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if prefer_symlink:
        try:
            # relative to the physical folder: the kernel resolves ".." from where the link really is
            os.symlink(os.path.relpath(os.path.realpath(real), os.path.realpath(dst.parent)), dst)
            return
        except (OSError, ValueError):  # no symlink rights (Windows) or another drive
            pass
    try:
        os.link(real, dst)
        return
    except OSError:
        pass
    shutil.copy2(real, dst)
