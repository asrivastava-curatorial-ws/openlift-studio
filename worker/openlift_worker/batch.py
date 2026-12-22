"""Batch digitisation: watch a folder with one subfolder per object; each object gets one job and, if
chosen, an archival package with its digitisation report.

A subfolder is processed once its photos or video stop changing for ``stable_seconds`` (so copying from a
camera card is never picked up half-way). State lives in the library database, so a restart continues
where it stopped; a job that was running is picked up again by its id. Objects can be retried or forgotten.

Optional metadata CSV: one row per object, a column named ``folder`` (the subfolder's name) and any of
title, identifier, description, subject, creator, institution, place, date, rights, licence.
"""

from __future__ import annotations

import csv
import json
import shutil
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .paths import AppPaths
from .pipelines import IMAGE_EXT, VIDEO_EXT

MEDIA_EXT = set(IMAGE_EXT) | set(VIDEO_EXT)
ARCHIVE_FIELDS = ("title", "identifier", "description", "subject", "creator", "institution", "place", "date",
                  "rights", "licence")
RESULT_KINDS = {"mesh", "splat", "cad", "pointcloud"}


@dataclass
class BatchConfig:
    enabled: bool = False
    folder: str = ""
    output: str = ""                     # "" = <folder>/OpenLift results
    pipeline: str = "photos_to_splat"
    params: dict = field(default_factory=lambda: {"quality": "standard", "background": "keep", "extract_mesh": True})
    archive: bool = True
    archive_params: dict = field(default_factory=dict)      # defaults for every object (institution, rights, …)
    metadata_csv: str = ""
    stable_seconds: int = 60

    def output_dir(self) -> Path | None:
        if self.output:
            return Path(self.output)
        return Path(self.folder) / "OpenLift results" if self.folder else None


class BatchService:
    def __init__(self, paths: AppPaths, engine, interval: float = 10.0):
        self.paths = paths
        self.engine = engine
        self.interval = interval
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_scan: float | None = None
        self.last_error: str | None = None
        self._init_db()

    # ----------------------------------------------------------------- storage
    @property
    def config_path(self) -> Path:
        return self.paths.root / "batch.json"

    def _db(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.paths.root / "library.sqlite", timeout=10)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        self.paths.root.mkdir(parents=True, exist_ok=True)
        with self._db() as con:
            con.execute("CREATE TABLE IF NOT EXISTS batch_objects (name TEXT PRIMARY KEY, folder TEXT, signature TEXT, "
                        "media INTEGER, status TEXT, job_id TEXT, archive_job_id TEXT, report TEXT, output TEXT, "
                        "error TEXT, first_seen REAL, updated REAL)")

    def config(self) -> BatchConfig:
        try:
            d = json.loads(self.config_path.read_text("utf-8"))
            known = BatchConfig.__dataclass_fields__
            return BatchConfig(**{k: v for k, v in d.items() if k in known})
        except (OSError, ValueError, TypeError):
            return BatchConfig()

    def set_config(self, data: dict) -> BatchConfig:
        cur = asdict(self.config())
        for k, v in (data or {}).items():
            if k in cur:
                cur[k] = v
        cfg = BatchConfig(**cur)
        cfg.stable_seconds = max(5, min(3600, int(cfg.stable_seconds)))
        if cfg.pipeline not in self.engine.pipelines:
            raise ValueError(f"unknown tool {cfg.pipeline}")
        p = self.engine.pipelines[cfg.pipeline]
        if not any("folder" in i.kinds for i in p.inputs):
            raise ValueError(f"{p.title} does not take a folder of photos; choose a capture tool")
        if cfg.enabled:
            if not cfg.folder or not Path(cfg.folder).is_dir():
                raise ValueError("Choose an existing folder to watch")
            p.resolve_params(cfg.params)          # raises on bad values
        if cfg.metadata_csv and not Path(cfg.metadata_csv).is_file():
            raise ValueError("The metadata CSV file does not exist")
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(cfg), indent=1), "utf-8")
        tmp.replace(self.config_path)
        return cfg

    def objects(self) -> list[dict]:
        with self._db() as con:
            rows = con.execute("SELECT * FROM batch_objects ORDER BY first_seen DESC").fetchall()
        return [dict(r) for r in rows]

    def _set(self, name: str, **kw) -> None:
        kw["updated"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in kw)
        with self._db() as con:
            con.execute(f"UPDATE batch_objects SET {cols} WHERE name = ?", (*kw.values(), name))

    def retry(self, name: str) -> None:
        with self._db() as con:
            if not con.execute("SELECT 1 FROM batch_objects WHERE name = ?", (name,)).fetchone():
                raise KeyError(name)
        self._set(name, status="waiting", job_id=None, archive_job_id=None, error=None, report=None, signature="")

    def forget(self, name: str) -> None:
        with self._db() as con:
            con.execute("DELETE FROM batch_objects WHERE name = ?", (name,))

    def status(self) -> dict:
        return {"config": asdict(self.config()), "objects": self.objects(), "last_scan": self.last_scan,
                "last_error": self.last_error, "running": bool(self._thread and self._thread.is_alive())}

    # ----------------------------------------------------------------- loop
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="batch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                if self.config().enabled:
                    self.scan()
            except Exception as e:  # noqa: BLE001 - keep watching
                self.last_error = str(e)

    @staticmethod
    def signature(folder: Path) -> tuple[str, int, float]:
        n, size, newest = 0, 0, 0.0
        for f in folder.rglob("*"):
            if f.is_file() and f.suffix.lower() in MEDIA_EXT:
                st = f.stat()
                n += 1
                size += st.st_size
                newest = max(newest, st.st_mtime)
        return f"{n}:{size}:{int(newest)}", n, newest

    def _metadata(self, cfg: BatchConfig, name: str) -> dict:
        meta = {k: v for k, v in (cfg.archive_params or {}).items() if k in ARCHIVE_FIELDS or k in ("include_sources", "zip")}
        meta.setdefault("title", name.replace("_", " "))
        meta.setdefault("identifier", name)
        if cfg.metadata_csv:
            try:
                with open(cfg.metadata_csv, newline="", encoding="utf-8-sig") as f:
                    for row in csv.DictReader(f):
                        if (row.get("folder") or "").strip() == name:
                            meta.update({k: v.strip() for k, v in row.items() if k in ARCHIVE_FIELDS and v and v.strip()})
                            break
            except OSError as e:
                self.last_error = f"metadata CSV: {e}"
        return meta

    def scan(self, now_ok: bool = False) -> dict:
        """One pass: find new objects, start jobs for settled ones, follow running ones."""
        with self._lock:
            cfg = self.config()
            self.last_scan = time.time()
            if not cfg.folder or not Path(cfg.folder).is_dir():
                return {"error": "the watched folder is not available"}
            out_dir = cfg.output_dir()
            known = {o["name"]: o for o in self.objects()}
            for sub in sorted(Path(cfg.folder).iterdir()):
                if not sub.is_dir() or sub.name.startswith((".", "_")) or (out_dir and sub.resolve() == out_dir.resolve()):
                    continue
                sig, n, newest = self.signature(sub)
                o = known.get(sub.name)
                if o is None:
                    with self._db() as con:
                        con.execute("INSERT OR IGNORE INTO batch_objects (name, folder, signature, media, status, "
                                    "first_seen, updated) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                    (sub.name, str(sub), sig, n, "waiting" if n else "empty", time.time(), time.time()))
                    o = {"name": sub.name, "signature": sig, "status": "waiting" if n else "empty", "media": n}
                    known[sub.name] = o
                    if not now_ok:
                        continue          # settle first: look again on the next pass
                status = o["status"]
                if status in ("waiting", "empty"):
                    if n == 0:
                        if status != "empty":
                            self._set(sub.name, status="empty", signature=sig, media=0)
                        continue
                    settled = sig == o.get("signature") and time.time() - newest >= cfg.stable_seconds
                    if not (settled or now_ok):
                        self._set(sub.name, signature=sig, media=n, status="waiting")
                        continue
                    self._start(cfg, sub, sig, n)
                elif status == "done" and sig != o.get("signature"):
                    self._set(sub.name, status="changed", error="New or changed photos since it was processed: retry to redo it.")
            for o in self.objects():
                if o["status"] in ("processing", "archiving"):
                    self._follow(cfg, o)
            return {"objects": len(known)}

    def _start(self, cfg: BatchConfig, sub: Path, sig: str, n: int) -> None:
        try:
            job = self.engine.submit_pipeline(cfg.pipeline, {"media": [str(sub)]}, dict(cfg.params))
            self._set(sub.name, status="processing", job_id=job.id, signature=sig, media=n, error=None)
        except Exception as e:  # noqa: BLE001
            self._set(sub.name, status="failed", signature=sig, media=n, error=str(e))

    def _follow(self, cfg: BatchConfig, o: dict) -> None:
        jid = o["archive_job_id"] if o["status"] == "archiving" else o["job_id"]
        job = self.engine.jobs.get(jid) if jid else None
        if job is None:
            self._set(o["name"], status="failed", error="The job is gone (deleted?). Retry to run it again.")
            return
        if job.status in ("queued", "running"):
            return
        if job.status != "succeeded":
            self._set(o["name"], status="failed", error=job.error or f"Job {job.status}")
            return
        if o["status"] == "processing":
            if not cfg.archive:
                self._set(o["name"], status="done", output=job.job_dir)
                return
            files = [a["path"] for a in job.artifacts
                     if a.get("kind") in RESULT_KINDS and not a.get("preview") and Path(a.get("path", "")).is_file()]
            if not files:
                self._set(o["name"], status="done", output=job.job_dir, error="No results to archive")
                return
            try:
                aj = self.engine.submit_pipeline("archive", {"files": files}, self._metadata(cfg, o["name"]))
                self._set(o["name"], status="archiving", archive_job_id=aj.id)
            except Exception as e:  # noqa: BLE001
                self._set(o["name"], status="failed", error=f"archive: {e}")
            return
        # archive finished: copy the package next to the other objects' results
        bag = Path(job.outputs.get("bag_dir") or "")
        report = job.outputs.get("report_path")
        dest = None
        out_dir = cfg.output_dir()
        if out_dir and bag.is_dir():
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                dest = out_dir / o["name"]
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(bag, dest)
                z = job.outputs.get("bag_zip")
                if z and Path(z).is_file():
                    shutil.copyfile(z, out_dir / f"{o['name']}.zip")
                report = str(dest / "data" / "report.html")
            except OSError as e:
                self._set(o["name"], status="done", report=report, output=str(bag), error=f"copy to {out_dir}: {e}")
                return
        self._set(o["name"], status="done", report=report, output=str(dest or bag), error=None)
