"""Job engine: queues, step execution inside backend environments, persistence."""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .envs import EnvManager, InstallError, Reporter
from .events import EventBus
from .manifest import BackendManifest
from .models import ModelError, ModelManager
from .paths import AppPaths
from .procs import Cancelled, ProcessFailed, run_streaming
from .settings import SettingsStore
from . import hardware
from . import storage as storage_mod

TERMINAL = {"succeeded", "failed", "cancelled", "interrupted"}
TQDM_RE = re.compile(r"(\d{1,3})%\|")


@dataclass
class StepSpec:
    id: str
    title: str
    backend: str | None = None
    adapter: str | None = None
    params: dict = field(default_factory=dict)
    weight: float = 1.0
    internal: str | None = None          # "install_env" | "download_model"
    # model ids of `backend` this step needs; "a|b|c" means any one of them (the first that is downloaded)
    models: list[str] = field(default_factory=list)
    optional: list[str] = field(default_factory=list)  # used when downloaded, never asked for


@dataclass
class StepState:
    id: str
    title: str
    backend: str | None
    adapter: str | None
    params: dict
    weight: float
    internal: str | None
    models: list[str]
    status: str = "pending"
    progress: float = 0.0
    message: str = ""
    started: float | None = None
    ended: float | None = None
    metrics: dict = field(default_factory=dict)
    error: str | None = None
    optional: list[str] = field(default_factory=list)

    @classmethod
    def from_spec(cls, s: StepSpec) -> "StepState":
        return cls(id=s.id, title=s.title, backend=s.backend, adapter=s.adapter, params=dict(s.params),
                   weight=s.weight, internal=s.internal, models=list(s.models), optional=list(s.optional))


@dataclass
class Job:
    id: str
    kind: str                 # pipeline | install | download
    pipeline: str
    title: str
    inputs: dict
    params: dict
    steps: list[StepState]
    job_dir: str
    status: str = "queued"
    progress: float = 0.0
    message: str = ""
    created: float = field(default_factory=time.time)
    started: float | None = None
    ended: float | None = None
    error: str | None = None
    artifacts: list[dict] = field(default_factory=list)
    outputs: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    # what made the results: app version, engines (recipe, pinned sources, model commits), hardware,
    # peak memory and time. Filled when a pipeline job ends.
    provenance: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Job":
        d = dict(d)
        d["steps"] = [StepState(**s) for s in d.get("steps", [])]
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def summary(self) -> dict:
        d = self.to_dict()
        for s in d["steps"]:
            s.pop("params", None)
        return d


class StepError(Exception):
    pass



def _folder_bytes(folder: Path) -> int:
    """Size of a job folder; symbolic links (e.g. to the songs a style was learned from) count as links."""
    total = 0
    for root, _dirs, files in os.walk(folder, followlinks=False):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total

class Engine:
    """Runs pipeline jobs (one at a time on the GPU queue) and install/download jobs (IO queue)."""

    def __init__(self, paths: AppPaths, store: SettingsStore, envs: EnvManager, models: ModelManager,
                 manifests: dict[str, BackendManifest], adapters_dir: Path, bus: EventBus,
                 pipelines: dict[str, Any] | None = None):
        self.paths = paths
        self.store = store
        self.envs = envs
        self.models = models
        self.manifests = manifests
        self.adapters_dir = adapters_dir
        self.bus = bus
        self.pipelines = pipelines or {}
        self.jobs: dict[str, Job] = {}
        # extra context for adapters (annotations, where inputs came from); set by the server
        self.spec_extras: Callable[[Job], dict] | None = None
        self._cancel: dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self._last_pub: dict[str, float] = {}
        self._last_save: dict[str, float] = {}
        self._queues = {"gpu": queue.Queue(), "io": queue.Queue()}
        self._threads: list[threading.Thread] = []
        self.maintenance: str | None = None   # set while the storage folder is being changed
        self._load_existing()

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        for name, q in self._queues.items():
            t = threading.Thread(target=self._worker_loop, args=(q,), name=f"openlift-{name}", daemon=True)
            t.start()
            self._threads.append(t)

    def reload_jobs(self, keep: set[str] | None = None) -> None:
        """Re-read the job index (after job folders moved); jobs in ``keep`` stay as they are."""
        keep = keep or set()
        with self._lock:
            kept = {k: v for k, v in self.jobs.items() if k in keep}
            self.jobs = {}
            self._load_existing(skip=keep)
            self.jobs.update(kept)

    def _load_existing(self, skip: set[str] | None = None) -> None:
        for jf in sorted(self.paths.jobs.glob("*/job.json")):
            if skip and jf.parent.name in skip:
                continue
            try:
                job = Job.from_dict(json.loads(jf.read_text("utf-8")))
            except Exception:
                continue
            if job.status not in TERMINAL:
                job.status = "interrupted"
                job.message = "The app was closed while this job was running."
                for s in job.steps:
                    if s.status in ("running", "pending"):
                        s.status = "interrupted" if s.status == "running" else s.status
                self._save(job, force=True)
            self.jobs[job.id] = job

    # ------------------------------------------------------------ submission
    def _new_job(self, kind: str, pipeline: str, title: str, inputs: dict, params: dict,
                 specs: list[StepSpec], base: Path | None = None) -> Job:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        jid = f"{stamp}-{pipeline.replace(':', '-')}-{uuid.uuid4().hex[:6]}"
        if base is None:
            base = Path(self.store.settings.output_dir) if self.store.settings.output_dir else self.paths.results
        job_dir = base / jid
        job_dir.mkdir(parents=True, exist_ok=True)
        job = Job(id=jid, kind=kind, pipeline=pipeline, title=title, inputs=inputs, params=params,
                  steps=[StepState.from_spec(s) for s in specs], job_dir=str(job_dir))
        # Jobs outside the data dir still need an index entry so the list survives restarts.
        if base != self.paths.jobs:
            link = self.paths.jobs / jid
            link.mkdir(parents=True, exist_ok=True)
            (link / "job.ref").write_text(str(job_dir), "utf-8")
        with self._lock:
            self.jobs[jid] = job
            self._cancel[jid] = threading.Event()
        self._save(job, force=True)
        self._publish(job, force=True)
        return job

    def _check_open(self) -> None:
        if self.maintenance:
            raise StepError(f"{self.maintenance}. Try again when it has finished.")
        if not self.paths.storage_available():
            raise StepError(f"The storage folder {self.paths.storage} is not available. Connect its drive, "
                            "or choose another folder in Settings → Storage.")
        self.paths.ensure()

    def submit_pipeline(self, pipeline_id: str, inputs: dict, params: dict) -> Job:
        self._check_open()
        p = self.pipelines.get(pipeline_id)
        if p is None:
            raise KeyError(f"unknown pipeline {pipeline_id}")
        params = p.resolve_params(params)
        p.validate(inputs, params)
        missing = self.missing_requirements(pipeline_id, inputs, params)
        if missing:
            raise StepError("Missing components: " + "; ".join(m["label"] for m in missing))
        specs = p.build(inputs, params)
        job = self._new_job("pipeline", pipeline_id, p.job_title(inputs, params), inputs, params, specs)
        self._queues["gpu"].put(job.id)
        return job

    def submit_install(self, backend_id: str, model_ids: list[str] | None = None, env: bool = True) -> Job:
        self._check_open()
        m = self.manifests[backend_id]
        specs: list[StepSpec] = []
        base = self.manifests.get(m.base) if m.base else None
        if env and base is not None and not self.envs.is_ready(base):  # e.g. Pixal3D builds on TRELLIS.2
            specs.append(StepSpec(id="base-env", title=f"Install {base.title}", backend=base.id, internal="install_env",
                                  weight=max(1.0, base.approx_install_gb)))
        if env and not m.external:
            specs.append(StepSpec(id="env", title=f"Install {m.title}", backend=m.id, internal="install_env",
                                  weight=max(1.0, m.approx_install_gb)))
        wanted = model_ids if model_ids is not None else [s.id for s in m.models if s.required or s.default]
        # gated models last: without an accepted licence or a token they stop the job, so everything
        # else is downloaded first (2.2.0: Parler's tokenizer was skipped after its gated model failed)
        wanted = sorted(wanted, key=lambda mid: bool(m.model(mid).gated))
        for mid in wanted:
            spec = m.model(mid)
            if self.models.status(m, spec)["state"] != "ready":
                specs.append(StepSpec(id=f"model-{mid}", title=f"Download {spec.title}", backend=m.id,
                                      internal="download_model", params={"model": mid},
                                      weight=max(0.2, spec.size_gb)))
        if not specs:
            raise StepError(f"{m.title} is already installed with its models.")
        title = f"Install {m.title}" if env else f"Download models for {m.title}"
        job = self._new_job("install", f"install:{m.id}", title, {}, {"backend": m.id, "models": wanted}, specs)
        self._queues["io"].put(job.id)
        return job

    def submit_storage_change(self, picked: str | Path, mode: str = "move", include_jobs: bool = True,
                              delete_old: bool = False) -> Job:
        """Move (or switch) the storage folder as a job of its own; nothing else may run meanwhile."""
        with self._lock:
            if self.maintenance:
                raise StepError("The storage folder is already being changed.")
            active = [j.title for j in self.jobs.values() if j.status in ("queued", "running")]
            if active:
                raise StepError("Finish or cancel the running jobs first: " + "; ".join(active[:3]))
            p = storage_mod.plan(self.paths, picked, include_jobs=include_jobs)
            if p["problems"]:
                raise StepError(" ".join(p["problems"]))
            self.maintenance = "OpenLift is changing its storage folder"
        try:
            verb = {"move": "Move", "fresh": "Switch", "adopt": "Use"}.get("adopt" if p["adopt"] else mode, "Move")
            spec = StepSpec(id="storage", title=f"{verb} storage to {p['target']}", backend="", internal="storage",
                            weight=1.0, params={"picked": str(picked), "mode": mode, "include_jobs": include_jobs,
                                                "delete_old": delete_old})
            # the job's own folder stays in the data folder: it must not move with the results
            job = self._new_job("maintenance", "storage", f"Storage folder → {p['target']}", {},
                                {"target": p["target"], "mode": mode}, [spec], base=self.paths.jobs)
        except Exception:
            self.maintenance = None
            raise
        self._queues["io"].put(job.id)
        return job

    def missing_requirements(self, pipeline_id: str, inputs: dict, params: dict) -> list[dict]:
        p = self.pipelines[pipeline_id]
        return self.missing(p.requirements(inputs, p.resolve_params(params)))

    def missing(self, requirements: list[tuple[str, list[str]]]) -> list[dict]:
        """What still has to be installed or downloaded for [(engine, [models])]."""
        out: list[dict] = []
        seen: set = set()
        for backend_id, model_ids in requirements:
            m = self.manifests[backend_id]
            st = self.envs.status(m)
            if st["state"] not in ("installed", "ready"):
                state = "needs an update" if st["state"] == "outdated" else st["state"].replace("_", " ")
                label = f"{m.title} ({'set its path in Settings' if m.external else state})"
                if (backend_id, None) not in seen:
                    out.append({"backend": backend_id, "model": None, "state": st["state"], "label": label})
                seen.add((backend_id, None))
            for mid in model_ids:
                choices = mid.split("|")
                if self.pick_model(m, mid) is None:
                    spec = m.model(choices[0])
                    label = f"{spec.title} (not downloaded)" if len(choices) == 1 else \
                        f"{m.title}: download a model, e.g. {spec.title}"
                    if (backend_id, choices[0]) not in seen:
                        out.append({"backend": backend_id, "model": choices[0], "state": "missing", "label": label})
                    seen.add((backend_id, choices[0]))
        return out

    def pick_model(self, m: BackendManifest, mid: str) -> str | None:
        """The model to use for a requirement: the id itself, or for "a|b|c" the first that is downloaded."""
        for one in mid.split("|"):
            if self.models.status(m, m.model(one))["state"] == "ready":
                return one
        return None

    # ------------------------------------------------------------ control
    def cancel(self, job_id: str) -> Job:
        job = self.jobs[job_id]
        ev = self._cancel.get(job_id)
        if job.status == "queued":
            job.status = "cancelled"
            job.ended = time.time()
            job.message = "Cancelled before start"
            self._save(job, force=True)
            self._publish(job, force=True)
        elif ev is not None:
            ev.set()
        return job

    def delete(self, job_id: str, remove_files: bool = True) -> None:
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.status in ("running", "queued"):
            raise StepError("Cancel the job before deleting it.")
        with self._lock:
            self.jobs.pop(job_id, None)
        if remove_files:
            shutil.rmtree(job.job_dir, ignore_errors=True)
            shutil.rmtree(self.paths.jobs / job_id, ignore_errors=True)
        self.bus.publish("job.deleted", {"id": job_id})

    FINISHED = ("succeeded", "failed", "cancelled", "interrupted")

    def cleanup(self, statuses: list[str] | None = None, older_than_days: float | None = None,
                dry_run: bool = False) -> dict:
        """Delete finished jobs and their folders in bulk (Jobs → Clean up).

        Picks jobs whose status is in ``statuses`` (default: failed, cancelled, interrupted) and, with
        ``older_than_days``, that were created before then. Running and queued jobs are never touched.
        A House style job that succeeded is always kept: Text → Song reads the style from its folder.
        With ``dry_run`` nothing is deleted; the answer says what would be.
        """
        wanted = set(statuses or ("failed", "cancelled", "interrupted")) & set(self.FINISHED)
        cutoff = time.time() - float(older_than_days) * 86400 if older_than_days else None
        chosen: list[Job] = []
        kept_styles = 0
        for job in list(self.jobs.values()):
            if job.status not in wanted or (cutoff is not None and job.created > cutoff):
                continue
            if job.kind == "pipeline" and job.pipeline == "learn_style" and job.status == "succeeded":
                kept_styles += 1
                continue
            chosen.append(job)
        size = sum(_folder_bytes(Path(j.job_dir)) for j in chosen)
        deleted = []
        if not dry_run:
            for j in chosen:
                try:
                    self.delete(j.id)
                    deleted.append(j.id)
                except (KeyError, StepError):  # started again or deleted meanwhile
                    pass
        return {"count": len(chosen) if dry_run else len(deleted), "bytes": size, "kept_styles": kept_styles,
                "ids": [j.id for j in chosen] if dry_run else deleted, "dry_run": dry_run}

    def rerun(self, job_id: str) -> Job:
        old = self.jobs[job_id]
        if old.kind == "maintenance":
            raise StepError("Change the storage folder again from Settings → Storage.")
        if old.kind == "pipeline":
            return self.submit_pipeline(old.pipeline, old.inputs, old.params)
        return self.submit_install(old.params["backend"], old.params.get("models"))

    # ------------------------------------------------------------ persistence/events
    def _save(self, job: Job, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_save.get(job.id, 0) < 2.0:
            return
        self._last_save[job.id] = now
        p = Path(job.job_dir) / "job.json"
        tmp = p.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(job.to_dict(), indent=1, default=str), "utf-8")
            os.replace(tmp, p)
            if Path(job.job_dir).parent != self.paths.jobs:
                idx = self.paths.jobs / job.id / "job.json"
                idx.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, idx)
        except OSError:
            pass

    def _publish(self, job: Job, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_pub.get(job.id, 0) < 0.3:
            return
        self._last_pub[job.id] = now
        self.bus.publish("job", job.summary())

    def _update_progress(self, job: Job) -> None:
        total = sum(s.weight for s in job.steps) or 1.0
        done = sum(s.weight * (1.0 if s.status in ("succeeded", "skipped") else s.progress) for s in job.steps)
        job.progress = max(0.0, min(1.0, done / total))

    # ------------------------------------------------------------ execution
    def _worker_loop(self, q: queue.Queue) -> None:
        while True:
            job_id = q.get()
            job = self.jobs.get(job_id)
            if job is None or job.status != "queued":
                continue
            try:
                self._run_job(job)
            except Exception:  # pragma: no cover - last resort
                job.status = "failed"
                job.error = traceback.format_exc()
                self._save(job, force=True)
                self._publish(job, force=True)

    def _log_writer(self, job: Job):
        log_path = Path(job.job_dir) / "log.txt"
        fh = open(log_path, "a", encoding="utf-8", errors="replace")
        state = {"last_cr": 0.0}

        def write(line: str, cr: bool = False) -> None:
            if cr:
                now = time.monotonic()
                if now - state["last_cr"] < 2.0:
                    return
                state["last_cr"] = now
            fh.write(line.rstrip() + "\n")
            fh.flush()
        return fh, write

    def _run_job(self, job: Job) -> None:
        cancel = self._cancel.setdefault(job.id, threading.Event())
        job.status = "running"
        job.started = time.time()
        self._save(job, force=True)
        self._publish(job, force=True)
        fh, log = self._log_writer(job)
        log(f"=== {job.title} ({job.id}) started {time.strftime('%Y-%m-%d %H:%M:%S')}")
        sampler = None
        if job.kind == "pipeline":
            try:
                sampler = hardware.PeakSampler(self.store.settings.gpu_index).start()
            except Exception:  # pragma: no cover - monitoring must never stop a job
                sampler = None
        try:
            for step in job.steps:
                if cancel.is_set():
                    raise Cancelled()
                if step.params.get("_skip"):
                    step.status = "skipped"
                    continue
                step.status = "running"
                step.started = time.time()
                job.message = step.title
                self._publish(job, force=True)
                log(f"--- step {step.id}: {step.title}")
                try:
                    if step.internal == "install_env":
                        self._step_install_env(job, step, cancel, log)
                    elif step.internal == "download_model":
                        self._step_download_model(job, step, cancel, log)
                    elif step.internal == "storage":
                        self._step_storage(job, step, cancel, log)
                    else:
                        self._step_adapter(job, step, cancel, log)
                except Cancelled:
                    step.status = "cancelled"
                    step.ended = time.time()
                    raise
                except Exception as e:
                    step.status = "failed"
                    step.ended = time.time()
                    step.error = str(e)
                    raise
                step.status = "succeeded"
                step.progress = 1.0
                step.ended = time.time()
                self._update_progress(job)
                self._save(job, force=True)
                self._publish(job, force=True)
            job.status = "succeeded"
            job.message = "Done"
            job.progress = 1.0
        except Cancelled:
            job.status = "cancelled"
            job.message = "Cancelled"
            log("=== cancelled by user")
        except Exception as e:
            job.status = "failed"
            job.error = str(e)
            job.message = str(e).splitlines()[0][:300] if str(e) else type(e).__name__
            log("=== FAILED: " + str(e))
            if not isinstance(e, (StepError, ProcessFailed, InstallError, ModelError)):
                log(traceback.format_exc())
        finally:
            job.ended = time.time()
            for s in job.steps:
                if s.status == "pending" and job.status != "succeeded":
                    s.status = "skipped"
            if job.kind == "pipeline":
                try:
                    job.provenance = self._provenance(job, sampler.stop() if sampler else {})
                except Exception as e:  # pragma: no cover
                    log(f"(could not record provenance: {e})")
            log(f"=== finished: {job.status} in {job.ended - (job.started or job.ended):.1f}s")
            fh.close()
            self._save(job, force=True)
            self._publish(job, force=True)
            if job.kind == "install":
                self.bus.publish("backends.changed", {"backend": job.params.get("backend")})
            if job.kind == "maintenance":
                self.maintenance = None
                self.bus.publish("storage.changed", storage_mod.describe(self.paths, with_sizes=False))
                self.bus.publish("settings", self.store.public_view())
                self.bus.publish("backends.changed", {})

    # --- internal steps
    def _reporter(self, job: Job, step: StepState, cancel: threading.Event, log) -> Reporter:
        def progress(frac: float, msg: str) -> None:
            step.progress = max(0.0, min(1.0, frac))
            step.message = msg
            job.message = msg
            self._update_progress(job)
            self._publish(job)
            self._save(job)
        return Reporter(log=lambda line: log(line), progress=progress, cancelled=cancel)

    def _step_install_env(self, job: Job, step: StepState, cancel, log) -> None:
        m = self.manifests[step.backend]
        rep = self._reporter(job, step, cancel, log)
        self.envs.install(m, rep)
        self.models.forget_backend(m)

    def _step_storage(self, job: Job, step: StepState, cancel, log) -> None:
        rep = self._reporter(job, step, cancel, log)
        prm = step.params
        try:
            report = storage_mod.change(
                self.paths, self.store, self.envs, self.models, self.manifests, prm["picked"],
                mode=prm.get("mode", "move"), include_jobs=prm.get("include_jobs", True),
                delete_old=prm.get("delete_old", False), exclude_jobs={job.id},
                progress=rep.progress, log=rep.log, cancel=cancel,
                force_copy=bool(os.environ.get("OPENLIFT_STORAGE_FORCE_COPY")))
        except storage_mod.StorageError as e:
            raise StepError(str(e)) from None
        finally:
            self.reload_jobs(keep={job.id})
        step.metrics = {"moved": storage_mod.fmt_bytes(report.moved_bytes), "seconds": report.seconds}
        job.outputs["storage"] = report.target
        if report.needs_reinstall:
            job.warnings.append("These tools did not pass their check in the new place and need a reinstall "
                                "(Engines → Reinstall): " + ", ".join(report.needs_reinstall))
        for w in report.warnings or []:
            job.warnings.append(w)

    def _step_download_model(self, job: Job, step: StepState, cancel, log) -> None:
        m = self.manifests[step.backend]
        spec = m.model(step.params["model"])
        rep = self._reporter(job, step, cancel, log)
        self.models.download(m, spec, rep)

    # --- adapter steps
    def _provenance(self, job: Job, peak: dict) -> dict:
        """App version, engines with their recipe and pinned sources, model commits, hardware, peak
        memory and time: enough to say exactly what made a result."""
        from . import __version__
        engines: dict = {}
        for bid in sorted({s.backend for s in job.steps if s.backend}):
            m = self.manifests.get(bid)
            if m is None:
                continue
            stamp = (self.envs.read_stamp(m) or {}) if not m.external else {}
            models = {}
            for s in job.steps:
                if s.backend != bid:
                    continue
                for mid in s.models:
                    rec = self.models._state.get(self.models.key(bid, mid)) or {}
                    models[mid] = {k: rec[k] for k in ("repo", "commit") if rec.get(k)}
            engines[bid] = {"title": m.title, "recipe": stamp.get("fingerprint"),
                            "sources": {(st.dest or Path(st.url or "").stem): st.rev for st in m.steps
                                        if st.type == "git" and st.url},
                            "models": models, "licence": m.licence_class or ("non-commercial" if m.non_commercial else "")}
        try:
            hw = hardware.summary(hardware.profile(self.paths.root, self.paths.storage, self.store.settings.gpu_index))
        except Exception:  # pragma: no cover
            hw = {}
        return {"app": __version__, "engines": engines, "hardware": hw, "peak": peak,
                "seconds": round((job.ended or time.time()) - (job.started or time.time()), 1),
                "status": job.status}

    def _step_adapter(self, job: Job, step: StepState, cancel: threading.Event, log) -> None:
        m = self.manifests[step.backend]
        if not self.envs.is_ready(m) and not m.external:
            if self.envs.status(m)["state"] == "outdated":
                raise StepError(f"{m.title} needs an update: its install recipe changed since it was installed. "
                                f"Open Engines → {m.title} → Update (downloads are reused from the cache).")
            raise StepError(f"{m.title} is not installed. Open Engines → {m.title} → Install.")
        missing = [] if m.external else self.envs.missing_top_up(m)
        if missing:
            log(f"Adding {', '.join(missing)} to {m.title} (a small fix to its recipe; no rebuild)")
            try:
                self.envs.top_up(m, Reporter(log=log, cancelled=cancel))
            except Cancelled:
                raise
            except Exception as e:
                raise StepError(f"{m.title} needs {', '.join(missing)}, which could not be installed "
                                f"(this needs internet once): {str(e).splitlines()[0]}")
        backend_for_env = m
        if m.external:  # external programs are driven from the lightweight sfm env
            backend_for_env = self.manifests["sfm"]
            if not self.envs.is_ready(backend_for_env):
                raise StepError("Install the Camera solver (sfm) environment first; it runs the LichtFeld driver.")
        model_paths = {}
        used = []
        for mid in step.models:
            pick = self.pick_model(m, mid)
            if pick is None:
                raise StepError(f"Model not downloaded: {m.model(mid.split('|')[0]).title}. Open Engines → {m.title}.")
            used.append(pick)
        used += [mid for mid in step.optional if mid not in used and self.pick_model(m, mid)]
        for mid in used:
            model_paths[mid] = self.models.snapshot_path(m.id, mid)
        step.models = used  # what was really used, for the provenance record
        step_dir = Path(job.job_dir) / "steps" / step.id
        step_dir.mkdir(parents=True, exist_ok=True)
        s = self.store.settings
        # what the prompt enhancer wrote takes the place of the user's own values in the steps after it
        better = (job.outputs.get("enhanced") or {}).get("fields") or {} if step.adapter != "enhance_prompt" else {}
        spec = {
            "job_id": job.id, "step_id": step.id, "job_dir": job.job_dir, "step_dir": str(step_dir),
            "inputs": job.inputs, "params": {**job.params, **better, **step.params}, "outputs": dict(job.outputs),
            "models": model_paths, "backend_src": str(self.paths.backend_src(m.id)),
            "settings": {"lichtfeld_path": s.lichtfeld_path, "gpu_index": s.gpu_index},
            "paths": {"models": str(self.paths.models), "hf_cache": str(self.paths.hf_hub_cache),
                      "nunif_home": str(self.paths.nunif_home), "voices": str(self.paths.voices)},
            # Python of every installed tool, for adapters that hand work to another tool (Text → CAD
            # writes the program in the llm environment and builds it in the cad one).
            "pythons": {bid: str(self.paths.env_python(bid)) for bid, man in self.manifests.items()
                        if not man.external and self.paths.env_python(bid).exists()},
        }
        if self.spec_extras is not None:
            try:
                spec.update(self.spec_extras(job))
            except Exception as e:  # noqa: BLE001 - context is a help, never a reason to fail a step
                log(f"(adapter context unavailable: {e})", False)
        spec_path = step_dir / "spec.json"
        spec_path.write_text(json.dumps(spec, indent=1), "utf-8")
        env = self.envs.runtime_env(backend_for_env)
        env["OPENLIFT_SRC"] = str(self.paths.backend_src(m.id))
        if os.environ.get("OPENLIFT_REFERENCE_RASTERIZER"):
            env["OPENLIFT_REFERENCE_RASTERIZER"] = os.environ["OPENLIFT_REFERENCE_RASTERIZER"]
        py = self.paths.env_python(backend_for_env.id)
        cmd = [str(py), "-u", str(self.adapters_dir / f"{step.adapter}.py"), str(spec_path)]
        tail: deque[str] = deque(maxlen=60)
        errors: list[str] = []

        def on_line(line: str, cr: bool) -> None:
            if line.startswith("@@OL "):
                try:
                    ev = json.loads(line[5:])
                except ValueError:
                    log(line, cr)
                    return
                self._handle_event(job, step, ev, errors, log)
                return
            log(line, cr)
            if not cr:
                tail.append(line)
            if TQDM_RE.search(line):
                step.message = line.strip()[-160:]
                self._publish(job)

        log("$ " + " ".join(cmd))
        code = run_streaming(cmd, on_line=on_line, env=env, cancel_event=cancel, cwd=str(step_dir))
        if code != 0:
            msg = errors[-1] if errors else f"{step.title} failed (exit code {code})."
            if not errors:
                msg += "\n" + "\n".join(list(tail)[-12:])
            raise StepError(msg)

    def _handle_event(self, job: Job, step: StepState, ev: dict, errors: list[str], log) -> None:
        t = ev.get("type")
        if t == "progress":
            step.progress = max(0.0, min(1.0, float(ev.get("fraction", step.progress))))
            if ev.get("message"):
                step.message = str(ev["message"])
                job.message = step.message
            self._update_progress(job)
            self._publish(job)
            self._save(job)
        elif t == "artifact":
            art = {k: v for k, v in ev.items() if k != "type"}
            art["step"] = step.id
            job.artifacts = [a for a in job.artifacts if a.get("path") != art.get("path")] + [art]
            self._publish(job, force=True)
        elif t == "artifact_remove":
            job.artifacts = [a for a in job.artifacts if a.get("path") != ev.get("path")]
            self._publish(job, force=True)
        elif t == "output":
            job.outputs[str(ev["key"])] = ev.get("value")
        elif t == "metric":
            step.metrics[str(ev["key"])] = ev.get("value")
        elif t == "warning":
            job.warnings.append(str(ev.get("message", "")))
            log("WARNING: " + str(ev.get("message", "")))
            self._publish(job, force=True)
        elif t == "error":
            errors.append(str(ev.get("message", "error")))
            log("ERROR: " + str(ev.get("message", "")))
        elif t == "log":
            log(str(ev.get("message", "")))

    def shutdown(self, timeout: float = 8.0) -> None:
        """Cancel running jobs (their subprocess trees are terminated) before the worker exits."""
        for jid, ev in list(self._cancel.items()):
            job = self.jobs.get(jid)
            if job is not None and job.status == "running":
                ev.set()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not any(j.status == "running" for j in self.jobs.values()):
                break
            time.sleep(0.2)

    # ------------------------------------------------------------ queries
    def list(self) -> list[dict]:
        with self._lock:
            jobs = sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)
        return [j.summary() for j in jobs]

    def get(self, job_id: str) -> Job:
        return self.jobs[job_id]

    def read_log(self, job_id: str, tail: int = 400) -> str:
        job = self.jobs[job_id]
        p = Path(job.job_dir) / "log.txt"
        if not p.exists():
            return ""
        with open(p, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 400_000))
            data = f.read().decode("utf-8", errors="replace")
        return "\n".join(data.splitlines()[-tail:])

    def wait(self, job_id: str, timeout: float | None = None) -> Job:
        """Block until a job finishes (used by the CLI and tests)."""
        start = time.monotonic()
        while True:
            job = self.jobs[job_id]
            if job.status in TERMINAL:
                return job
            if timeout is not None and time.monotonic() - start > timeout:
                raise TimeoutError(job_id)
            time.sleep(0.2)
