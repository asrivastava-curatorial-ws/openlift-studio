"""The storage folder: where OpenLift keeps the big things — tool environments, sources, the Python
runtimes those environments use, model weights, caches and (by default) job results.

Changing it moves what is already there:

* Weights, caches and sources are plain files and simply move. Copies keep symlinks as symlinks
  and hard links as hard links (uv links environments to its cache, so the moved data stays the
  same size). On the same filesystem folders are renamed instead, which is instant.
* Tool environments contain absolute paths (script shebangs, pyvenv.cfg, .pth files, symlinks).
  They are rewritten for the new location and then checked by running
  each tool's own verification; a tool that fails is marked for a one-click reinstall instead of
  being left half-working.
* Nothing is deleted until everything has been copied and repaired. A failure or a cancel before
  that point rolls back and leaves the old location exactly as it was.

The data folder itself (settings, token, logs, the job index and the app's own runtime) never
moves, so the app still starts when the storage drive is unplugged and can say so.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import APP_ID, __version__
from .paths import AppPaths
from .procs import Cancelled, run_streaming

MARKER = ".openlift-storage.json"
SUBFOLDER = APP_ID
STAMP = ".openlift-stamp.json"
STAMP_BROKEN = ".openlift-stamp.needs-reinstall.json"
CHUNK = 8 * 1024 * 1024
HEADROOM = 2 * 1024**3          # keep this much free on the target after copying
COPY_RATE = 150 * 1024**2       # rough bytes/s for the time estimate
CATEGORY_TITLES = {"envs": "Tool environments", "models": "Model weights", "src": "Tool sources",
                   "python": "Python runtimes", "cache": "Download cache", "jobs": "Job results"}


class StorageError(Exception):
    pass


@dataclass
class Item:
    category: str          # envs | src | python | models | cache | jobs
    src: Path
    dst: Path
    policy: str            # replace | merge | skip (what to do when dst already exists)
    copy_only: bool = False  # the source must stay (shared with the app's own runtime)
    size: int = 0
    job_id: str | None = None


# ---------------------------------------------------------------------------- small helpers
def _exists(p: Path) -> bool:
    return p.exists() or p.is_symlink()


def _norm(p: Path | str) -> str:
    s = os.path.realpath(os.fspath(p))
    return os.path.normcase(s)


def same_path(a: Path | str, b: Path | str) -> bool:
    return _norm(a) == _norm(b)


def inside(child: Path | str, parent: Path | str) -> bool:
    """True when child is strictly inside parent."""
    c, p = _norm(child), _norm(parent)
    return c != p and c.startswith(p.rstrip(os.sep) + os.sep)


def existing_ancestor(p: Path) -> Path:
    p = Path(os.path.abspath(p))
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def free_bytes(p: Path) -> int:
    try:
        return shutil.disk_usage(existing_ancestor(p)).free
    except OSError:
        return 0


def same_fs(a: Path, b: Path) -> bool:
    try:
        return os.stat(existing_ancestor(a)).st_dev == os.stat(existing_ancestor(b)).st_dev
    except OSError:
        return False


def tree_size(path: Path, seen: set | None = None) -> int:
    """Bytes under path; each hard-linked file counted once (across calls sharing ``seen``)."""
    seen = set() if seen is None else seen
    try:
        st = os.lstat(path)
    except OSError:
        return 0
    if stat.S_ISREG(st.st_mode):
        if st.st_nlink > 1:
            key = (st.st_dev, st.st_ino)
            if key in seen:
                return 0
            seen.add(key)
        return st.st_size
    if not stat.S_ISDIR(st.st_mode):
        return 0
    total = 0
    stack = [os.fspath(path)]
    while stack:
        d = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                try:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif e.is_file(follow_symlinks=False):
                        st = e.stat(follow_symlinks=False)
                        if st.st_nlink > 1:
                            key = (st.st_dev, st.st_ino)
                            if key in seen:
                                continue
                            seen.add(key)
                        total += st.st_size
                except OSError:
                    pass
    return total


def _rm(p: Path) -> None:
    def onerror(func, path, _exc):  # read-only files (e.g. git objects on Windows)
        try:
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            func(path)
        except OSError:
            pass
    if p.is_symlink() or p.is_file():
        try:
            p.unlink()
        except OSError:
            pass
    elif p.is_dir():
        shutil.rmtree(p, onerror=onerror)


def _unique(p: Path) -> Path:
    n, q = 1, p
    while _exists(q):
        q = p.with_name(f"{p.name}.{n}")
        n += 1
    return q


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def read_marker(folder: Path) -> dict | None:
    try:
        return json.loads((folder / MARKER).read_text("utf-8"))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------- what is stored where
def _storage_items(paths: AppPaths, target: Path, *, tools: bool, include_jobs: bool,
                   exclude_jobs: set[str]) -> list[Item]:
    items: list[Item] = []
    runtime_here = paths.envs == paths.root / "envs"       # storage is the data folder: the app's own
    python_shared = paths.python == paths.root / "python"  # runtime (envs/core + its Python) lives here too

    def add(cat: str, src: Path, dst: Path, policy: str, copy_only: bool = False, job_id: str | None = None):
        if _exists(src):
            items.append(Item(cat, src, dst, policy, copy_only, job_id=job_id))

    if tools:
        if paths.envs.is_dir():
            for e in sorted(paths.envs.iterdir()):
                if not (runtime_here and e.name == "core"):
                    add("envs", e, target / "envs" / e.name, "replace")
        if paths.src.is_dir():
            for e in sorted(paths.src.iterdir()):
                add("src", e, target / "src" / e.name, "replace")
        if paths.python.is_dir():
            for e in sorted(paths.python.iterdir()):
                add("python", e, target / "python" / e.name, "skip", copy_only=python_shared)
        add("models", paths.models, target / "models", "merge")
        add("cache", paths.cache, target / "cache", "merge")
        add("voices", paths.voices, target / "voices", "merge")
    if include_jobs and paths.results.is_dir():
        for e in sorted(paths.results.iterdir()):
            # real job folders only (an index entry has job.ref and lives elsewhere)
            if e.is_dir() and e.name not in exclude_jobs and (e / "job.json").exists() and not (e / "job.ref").exists():
                add("jobs", e, target / "jobs" / e.name, "replace", job_id=e.name)
    return items


def usage(paths: AppPaths) -> dict[str, int]:
    """Bytes per category in the current storage folder (hard links counted once, envs first)."""
    seen: set = set()
    out = {k: 0 for k in CATEGORY_TITLES}
    for it in _storage_items(paths, paths.storage, tools=True, include_jobs=True, exclude_jobs=set()):
        out[it.category] += tree_size(it.src, seen)
    return out


def describe(paths: AppPaths, with_sizes: bool = True) -> dict:
    d = {"path": str(paths.storage), "default": str(paths.root), "custom": paths.custom_storage,
         "available": paths.storage_available(), "free_bytes": free_bytes(paths.storage),
         "results": str(paths.results), "titles": CATEGORY_TITLES}
    if with_sizes and d["available"]:
        d["usage"] = usage(paths)
        d["total_bytes"] = sum(d["usage"].values())
    return d


def resolve_target(paths: AppPaths, picked: Path | str) -> Path:
    """The folder that will become the storage folder. A chosen folder that already holds other
    things gets an ``openlift-studio`` subfolder, so OpenLift never mixes its files with yours and
    a missing drive is recognised (the subfolder vanishes with it)."""
    p = Path(os.path.expanduser(os.fspath(picked)))
    if not p.is_absolute():
        raise StorageError("Choose a full folder path.")
    if same_path(p, paths.root):
        return paths.root
    if not p.exists():
        return p
    if not p.is_dir():
        raise StorageError(f"{p} is a file, not a folder.")
    if (p / MARKER).exists():
        return p
    try:
        empty = not any(p.iterdir())
    except OSError as e:
        raise StorageError(f"Can't read {p}: {e.strerror or e}")
    return p if empty else p / SUBFOLDER


def _writable(folder: Path) -> bool:
    anc = existing_ancestor(folder)
    return os.access(anc, os.W_OK | os.X_OK)


def plan(paths: AppPaths, picked: Path | str, *, include_jobs: bool = True,
         exclude_jobs: set[str] | None = None) -> dict:
    """Everything the UI needs to confirm a change: target, mode, sizes, space, problems."""
    target = resolve_target(paths, picked)
    cur = paths.storage
    problems: list[str] = []
    notes: list[str] = []
    to_default = same_path(target, paths.root)
    marker = None if to_default else read_marker(target)
    adopt = marker is not None and not same_path(target, cur)
    if same_path(target, cur):
        problems.append("That is already the storage folder.")
    elif not to_default and (inside(target, paths.root) or inside(paths.root, target)):
        problems.append("Choose a folder outside OpenLift's data folder (or the data folder itself to go back to the default).")
    elif inside(target, cur) or inside(cur, target):
        problems.append("The new folder can't be inside the current storage folder, or the other way round.")
    if target.exists() and not to_default and marker is None:
        try:
            if any(target.iterdir()):
                problems.append(f"{target} already exists and has other files in it. Pick an empty folder.")
        except OSError as e:
            problems.append(f"Can't read {target}: {e.strerror or e}")
    if not _writable(target):
        problems.append(f"You don't have permission to write to {existing_ancestor(target)}.")

    available = paths.storage_available()
    if not available:
        notes.append(f"The current storage folder ({cur}) is not available, so nothing can be moved from it.")
    items = _storage_items(paths, target, tools=available and not adopt, include_jobs=include_jobs and available,
                           exclude_jobs=exclude_jobs or set()) if not problems else []
    seen: set = set()
    by_cat = {k: 0 for k in CATEGORY_TITLES}
    copy_bytes = 0
    fast = True
    for it in items:
        it.size = tree_size(it.src, seen)
        by_cat[it.category] += it.size
        if it.copy_only or not same_fs(it.src, target):
            copy_bytes += it.size
            fast = fast and it.size == 0
    move_bytes = sum(by_cat.values())
    jobs_bytes = by_cat.get("jobs", 0)
    free = free_bytes(target)
    if items and not problems and copy_bytes + HEADROOM > free:
        problems.append(f"Not enough free space there: {fmt_bytes(copy_bytes)} to copy, {fmt_bytes(free)} free.")
    if adopt:
        notes.append("This folder already holds an OpenLift storage folder; OpenLift will use what is in it.")
    if to_default:
        notes.append("This moves everything back into OpenLift's data folder.")
    return {"target": str(target), "picked": os.fspath(picked), "current": str(cur), "default": str(paths.root),
            "to_default": to_default, "adopt": adopt, "available": available, "fast": fast and bool(items),
            "move_bytes": move_bytes, "copy_bytes": copy_bytes, "jobs_bytes": jobs_bytes, "free_bytes": free,
            "by_category": by_cat, "eta_s": round(copy_bytes / COPY_RATE), "problems": problems, "notes": notes,
            "ok": not problems}


# ---------------------------------------------------------------------------- moving
class _Mover:
    """Moves items, keeping enough state to roll everything back until ``commit()``."""

    def __init__(self, progress: Callable[[int], None], cancel: threading.Event, force_copy: bool = False):
        self.progress = progress
        self.cancel = cancel
        self.force_copy = force_copy
        self.links: dict[tuple[int, int], str] = {}
        self.renamed: list[tuple[Path, Path]] = []
        self.created: list[Path] = []
        self.backups: list[tuple[Path, Path]] = []
        self.to_delete: list[Path] = []
        self.moved: list[Path] = []      # final locations, for the fix-up pass
        self.made_dirs: list[Path] = []  # parent folders this move created (removed again on rollback)

    def _mkparents(self, d: Path) -> None:
        missing: list[Path] = []
        q = d
        while not q.exists() and q.parent != q:
            missing.append(q)
            q = q.parent
        d.mkdir(parents=True, exist_ok=True)
        self.made_dirs.extend(reversed(missing))

    def transfer(self, src: Path, dst: Path, policy: str, copy_only: bool, size: int) -> None:
        if self.cancel.is_set():
            raise Cancelled()
        if _exists(dst):
            if policy == "skip":
                self.progress(size)
                if not copy_only:
                    self.to_delete.append(src)
                return
            if policy == "merge" and dst.is_dir() and src.is_dir() and not src.is_symlink():
                with os.scandir(src) as it:
                    children = sorted(Path(e.path) for e in it)
                for c in children:
                    sub = "replace" if c.name == "state.json" else ("merge" if c.is_dir() and not c.is_symlink() else "skip")
                    self.transfer(c, dst / c.name, sub, copy_only, tree_size(c, set()))
                if not copy_only:
                    self.to_delete.append(src)
                return
            backup = _unique(dst.with_name(dst.name + ".openlift-old"))
            os.rename(dst, backup)
            self.backups.append((dst, backup))
        self._mkparents(dst.parent)
        if not copy_only and not self.force_copy and same_fs(src, dst.parent):
            os.rename(src, dst)
            self.renamed.append((src, dst))
            self.moved.append(dst)
            self.progress(size)
            return
        self.created.append(dst)
        self._copy(src, dst)
        self.moved.append(dst)
        if not copy_only:
            self.to_delete.append(src)

    def _copy(self, src: Path, dst: Path) -> None:
        st = os.lstat(src)
        if stat.S_ISLNK(st.st_mode):
            self._copy_link(src, dst)
            return
        if stat.S_ISREG(st.st_mode):
            self._copy_file(src, dst, st)
            return
        if not stat.S_ISDIR(st.st_mode):
            return
        made: list[tuple[str, str]] = []
        stack = [(os.fspath(src), os.fspath(dst))]
        while stack:
            s, d = stack.pop()
            os.makedirs(d, exist_ok=True)
            made.append((s, d))
            with os.scandir(s) as it:
                for e in it:
                    if self.cancel.is_set():
                        raise Cancelled()
                    dp = os.path.join(d, e.name)
                    if e.is_symlink():
                        self._copy_link(Path(e.path), Path(dp))
                    elif e.is_dir(follow_symlinks=False):
                        stack.append((e.path, dp))
                    elif e.is_file(follow_symlinks=False):
                        self._copy_file(Path(e.path), Path(dp), e.stat(follow_symlinks=False))
        for s, d in reversed(made):  # deepest first, so read-only folders are fixed last
            try:
                shutil.copystat(s, d, follow_symlinks=False)
            except OSError:
                pass

    def _copy_file(self, src: Path, dst: Path, st: os.stat_result) -> None:
        if st.st_nlink > 1 and st.st_ino:
            key = (st.st_dev, st.st_ino)
            first = self.links.get(key)
            if first is not None:
                try:
                    os.link(first, dst)
                    return
                except OSError:
                    pass
            else:
                self.links[key] = os.fspath(dst)
        with open(src, "rb") as fi, open(dst, "wb") as fo:
            while True:
                if self.cancel.is_set():
                    raise Cancelled()
                buf = fi.read(CHUNK)
                if not buf:
                    break
                fo.write(buf)
                self.progress(len(buf))
        try:
            shutil.copystat(src, dst, follow_symlinks=False)
        except OSError:
            pass

    def _copy_link(self, src: Path, dst: Path) -> None:
        target = os.readlink(src)
        try:
            os.symlink(target, dst, target_is_directory=src.is_dir())
        except OSError:  # no symlink rights (Windows without developer mode): copy the content
            if src.is_dir():
                shutil.copytree(src, dst, symlinks=False)
            elif src.exists():
                shutil.copy2(src, dst)

    def rollback(self, log: Callable[[str], None]) -> None:
        for d in reversed(self.created):
            _rm(d)
        for s, d in reversed(self.renamed):
            try:
                os.rename(d, s)
            except OSError as e:
                log(f"could not move {d} back to {s}: {e}")
        for d, b in reversed(self.backups):
            if not _exists(d):
                try:
                    os.rename(b, d)
                except OSError as e:
                    log(f"could not restore {d}: {e}")
        for d in reversed(self.made_dirs):
            try:
                d.rmdir()
            except OSError:
                pass

    def commit(self, log: Callable[[str], None]) -> None:
        for s in self.to_delete:
            _rm(s)
            if _exists(s):
                log(f"could not delete the old copy {s}; you can remove it yourself")
        for _d, b in self.backups:
            _rm(b)


# ---------------------------------------------------------------------------- repairing paths
class _Remap:
    """Rewrites absolute paths that start with one of the old roots."""

    def __init__(self, old_roots: list[str], new_root: str):
        self.olds = sorted({o.rstrip("/\\") for o in old_roots if o}, key=len, reverse=True)
        self.new = new_root.rstrip("/\\")
        alt = "|".join(re.escape(o) for o in self.olds)
        self.rx = re.compile(f"({alt})(?=$|[\\\\/'\"\\s:;,)\\]}}])") if self.olds else None

    def path(self, p: str) -> str | None:
        for o in self.olds:
            if p == o or p.startswith(o + "/") or p.startswith(o + "\\"):
                return self.new + p[len(o):]
        return None

    def text(self, s: str) -> tuple[str, int]:
        if not self.rx:
            return s, 0
        return self.rx.subn(lambda _m: self.new, s)

    def json_value(self, v):
        if isinstance(v, str):
            r = self.path(v)
            return r if r is not None else v
        if isinstance(v, list):
            return [self.json_value(x) for x in v]
        if isinstance(v, dict):
            return {k: self.json_value(x) for k, x in v.items()}
        return v


def _fix_symlinks(tree: Path, remap: _Remap) -> int:
    fixed = 0
    if tree.is_symlink():
        candidates = [tree]
    elif tree.is_dir():
        candidates = []
        for dirpath, dirnames, filenames in os.walk(tree):
            for name in dirnames + filenames:
                p = os.path.join(dirpath, name)
                if os.path.islink(p):
                    candidates.append(Path(p))
    else:
        return 0
    for p in candidates:
        try:
            t = os.readlink(p)
        except OSError:
            continue
        if t.startswith("\\\\?\\"):
            t = t[4:]
        if not os.path.isabs(t):
            continue
        nt = remap.path(t)
        if nt is None:
            continue
        is_dir = os.path.isdir(nt)
        os.unlink(p)
        os.symlink(nt, p, target_is_directory=is_dir)
        fixed += 1
    return fixed


def _rewrite_text_file(f: Path, remap: _Remap) -> bool:
    try:
        if f.is_symlink() or not f.is_file() or f.stat().st_size > 4 * 1024 * 1024:
            return False
        raw = f.read_bytes()
    except OSError:
        return False
    if b"\0" in raw[:8192]:
        return False
    text = raw.decode("utf-8", errors="surrogateescape")
    new, n = remap.text(text)
    if not n:
        return False
    mode = f.stat().st_mode
    f.write_bytes(new.encode("utf-8", errors="surrogateescape"))
    os.chmod(f, stat.S_IMODE(mode))
    return True


def _site_packages(env: Path) -> list[Path]:
    if sys.platform == "win32":
        return [p for p in [env / "Lib" / "site-packages"] if p.is_dir()]
    return sorted(p for p in env.glob("lib/python*/site-packages") if p.is_dir())


def repair_env(env: Path, remap: _Remap) -> int:
    """Rewrite the absolute paths a virtual environment keeps in text files."""
    for stamp in (env / STAMP, env / STAMP_BROKEN):
        if stamp.exists():
            _rewrite_json(stamp, remap)
    files = [env / "pyvenv.cfg"]
    for bindir in (env / "bin", env / "Scripts"):
        if bindir.is_dir():
            files += [p for p in bindir.iterdir() if p.is_file() and not p.is_symlink()]
    for sp in _site_packages(env):
        files += list(sp.glob("*.pth")) + list(sp.glob("*.egg-link")) + list(sp.glob("*.dist-info/direct_url.json"))
    return sum(1 for f in files if f.exists() and _rewrite_text_file(f, remap))


def _rewrite_json(path: Path, remap: _Remap) -> bool:
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return False
    new = remap.json_value(data)
    if new == data:
        return False
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(new, indent=1, default=str), "utf-8")
    os.replace(tmp, path)
    return True


def _index_job(paths: AppPaths, job_dir: Path) -> None:
    """Point the job index (in the data folder) at a job folder."""
    jid = job_dir.name
    idx = paths.jobs / jid
    if same_path(job_dir, idx):
        _rm(idx / "job.ref")
        return
    idx.mkdir(parents=True, exist_ok=True)
    (idx / "job.ref").write_text(str(job_dir), "utf-8")
    shutil.copyfile(job_dir / "job.json", idx / "job.json")


# ---------------------------------------------------------------------------- the change itself
@dataclass
class Report:
    target: str
    mode: str
    moved_bytes: int = 0
    seconds: float = 0.0
    needs_reinstall: list[str] | None = None
    warnings: list[str] | None = None


def verify_envs(paths: AppPaths, envs, manifests: dict, log: Callable[[str], None]) -> list[str]:
    """Run each installed tool's own import check; mark failures for reinstall."""
    broken: list[str] = []
    for m in manifests.values():
        if m.external:
            continue
        stamp = paths.env_dir(m.id) / STAMP
        if not stamp.exists():
            continue
        out: list[str] = []
        try:
            code = run_streaming([str(paths.env_python(m.id)), "-c", m.verify or "import sys"],
                                 on_line=lambda line, _cr: out.append(line), env=envs.runtime_env(m), timeout=900)
        except Exception as e:  # noqa: BLE001
            code, out = -1, [str(e)]
        if code == 0:
            log(f"ok      {m.title}")
        else:
            log(f"FAILED  {m.title}: {' | '.join(out[-3:])}")
            os.replace(stamp, stamp.with_name(STAMP_BROKEN))
            broken.append(m.title)
    return broken


def _prune_shared_python(paths: AppPaths, moved_to: Path, log: Callable[[str], None]) -> None:
    """After copying the tools' Python runtimes away, keep only the one the app itself uses."""
    keep: set[str] = set()
    try:
        for line in (paths.root / "envs" / "core" / "pyvenv.cfg").read_text("utf-8").splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "home":
                home = Path(v.strip())
                for child in (paths.root / "python").iterdir():
                    if same_path(child, home) or inside(home, child):
                        keep.add(child.name)
    except OSError:
        return  # no core runtime found: keep everything
    if not keep:
        return
    # uv keeps minor-version links (cpython-3.10-… -> cpython-3.10.20-…); remove links before dirs
    children = sorted((paths.root / "python").iterdir(), key=lambda c: not c.is_symlink())
    for child in children:
        if child.name in keep or not child.name.startswith(("cpython-", "pypy-")):
            continue
        if (child.is_symlink() or child.is_dir()) and _exists(moved_to / "python" / child.name):
            _rm(child)
            log(f"removed the old copy of {child.name}")


def _cleanup_old_root(old: Path, paths: AppPaths, was_custom: bool, log: Callable[[str], None]) -> None:
    names = (("envs", "src", "python", "models", "cache", "voices", "jobs") if was_custom
             else ("src", "models", "cache", "voices"))
    for n in names:
        d = old / n
        if d.is_dir():
            _remove_empty_dirs(d)
    if was_custom:
        _rm(old / MARKER)
        try:
            old.rmdir()
        except OSError:
            log(f"the old storage folder {old} is not empty; check it and delete it yourself if you like")


def _remove_empty_dirs(d: Path) -> None:
    for dirpath, _dirnames, _filenames in sorted(os.walk(d, topdown=False), key=lambda t: -len(t[0])):
        try:
            os.rmdir(dirpath)
        except OSError:
            pass


def change(paths: AppPaths, store, envs, models, manifests: dict, picked: Path | str, *, mode: str = "move",
           include_jobs: bool = True, delete_old: bool = False, exclude_jobs: set[str] | None = None,
           progress: Callable[[float, str], None] | None = None, log: Callable[[str], None] | None = None,
           cancel: threading.Event | None = None, force_copy: bool = False) -> Report:
    """Switch the storage folder. ``mode``: "move" (bring everything along), "fresh" (start empty
    there; the old files are kept, or deleted with ``delete_old``) or "adopt" (use an existing
    OpenLift storage folder, e.g. after reinstalling the system)."""
    progress = progress or (lambda f, m: None)
    log = log or (lambda line: None)
    cancel = cancel or threading.Event()
    started = time.time()
    p = plan(paths, picked, include_jobs=include_jobs, exclude_jobs=exclude_jobs)
    if p["problems"]:
        raise StorageError(" ".join(p["problems"]))
    target = Path(p["target"])
    old = paths.storage
    was_custom = paths.custom_storage
    to_default = p["to_default"]
    if p["adopt"]:
        mode = "adopt"
    elif mode == "adopt":
        raise StorageError(f"{target} is not an OpenLift storage folder.")
    if mode not in ("move", "fresh", "adopt"):
        raise StorageError(f"unknown mode {mode}")
    warnings: list[str] = []
    rep = Report(target=str(target), mode=mode, warnings=warnings)

    items = _storage_items(paths, target, tools=(mode == "move" and p["available"]),
                           include_jobs=include_jobs and p["available"], exclude_jobs=exclude_jobs or set())
    seen: set = set()
    for it in items:
        it.size = tree_size(it.src, seen)
    total = max(1, sum(it.size for it in items))
    done = [0]
    last = [0.0]

    def tick(n: int) -> None:
        done[0] += n
        now = time.monotonic()
        if now - last[0] > 0.5:
            last[0] = now
            progress(0.85 * min(1.0, done[0] / total), f"Moving {fmt_bytes(done[0])} of {fmt_bytes(total)}")

    log(f"Storage: {old} -> {target} ({mode}); {len(items)} folders, {fmt_bytes(total if items else 0)}")
    mover = _Mover(tick, cancel, force_copy=force_copy)
    mover._mkparents(target)
    had_marker = (target / MARKER).exists()
    remap = _Remap([str(old), os.path.realpath(old)], str(target))
    try:
        for it in items:
            log(f"{'copy' if it.copy_only else 'move'} {it.src} -> {it.dst}")
            mover.transfer(it.src, it.dst, it.policy, it.copy_only, it.size)
        progress(0.86, "Updating paths")
        if mode == "adopt":
            m = read_marker(target) or {}
            if m.get("root") and not same_path(m["root"], target):
                log(f"storage was created at {m['root']}; updating its paths")
                adopt_remap = _Remap([m["root"]], str(target))
                for d in (target / "envs", target / "src", target / "python", target / "cache"):
                    if d.is_dir():
                        _fix_symlinks(d, adopt_remap)
                for env in (target / "envs").iterdir() if (target / "envs").is_dir() else []:
                    repair_env(env, adopt_remap)
                if (target / "models" / "state.json").exists():
                    _rewrite_json(target / "models" / "state.json", adopt_remap)
                for jf in (target / "jobs").glob("*/job.json"):
                    _rewrite_json(jf, adopt_remap)
        links = sum(_fix_symlinks(d, remap) for d in mover.moved)
        envs_fixed = 0
        for it in items:
            if it.category == "envs" and it.dst.is_dir():
                envs_fixed += repair_env(it.dst, remap)
        state = target / "models" / "state.json"
        if mode == "move" and state.exists():
            _rewrite_json(state, remap)
        for it in items:
            if it.category == "jobs" and (it.dst / "job.json").exists():
                _rewrite_json(it.dst / "job.json", remap)
        log(f"rewrote {envs_fixed} environment files and {links} links")
        if not to_default:
            (target / MARKER).write_text(json.dumps({"app": APP_ID, "version": __version__, "root": str(target),
                                                     "data_dir": str(paths.root), "created": time.time()}, indent=1))
    except BaseException as e:
        log(f"{'cancelled' if isinstance(e, Cancelled) else 'failed'}: rolling back ({e})")
        if not to_default and not had_marker:
            _rm(target / MARKER)
        mover.rollback(log)
        raise

    # switch: from here on the new folder is in use
    store.update({"storage_dir": "" if to_default else str(target)})
    paths.storage_root = None if to_default else target
    paths.ensure()
    models.reload()
    models.repair_refs(manifests)
    progress(0.88, "Checking the tools in their new place")
    broken = verify_envs(paths, envs, manifests, log) if mode in ("move", "adopt") else []
    rep.needs_reinstall = broken
    progress(0.96, "Removing the old copies")
    mover.commit(log)
    for it in items:
        if it.category == "jobs":
            _index_job(paths, it.dst)
    if mode == "adopt":
        for jf in sorted((target / "jobs").glob("*/job.json")):
            if not (paths.jobs / jf.parent.name).exists():
                _index_job(paths, jf.parent)
    if mode == "move" and any(it.category == "python" and it.copy_only for it in items):
        _prune_shared_python(paths, target, log)
    if mode in ("fresh", "adopt") and delete_old and p["available"]:
        for it in _storage_items(AppPaths(paths.root, old if was_custom else None), target, tools=True,
                                 include_jobs=False, exclude_jobs=set()):
            if not it.copy_only:
                _rm(it.src)
        if not was_custom:
            _prune_shared_python(paths, target if (target / "python").is_dir() else paths.root, log)
    if not same_path(old, target):
        _cleanup_old_root(old, paths, was_custom, warnings.append)
    rep.moved_bytes = sum(it.size for it in items)
    rep.seconds = round(time.time() - started, 1)
    progress(1.0, "Storage folder changed")
    for w in warnings:
        log(f"note: {w}")
    return rep
