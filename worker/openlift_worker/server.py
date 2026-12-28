"""HTTP API used by the desktop UI (and usable from scripts: every call needs the token)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import mimetypes
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, compat, hardware, system
from .envs import EnvManager
from .events import EventBus
from . import storage, voices
from .jobs import Engine, StepError
from .manifest import BackendManifest, load_manifests
from .models import ModelError, ModelManager
from .paths import AppPaths
from .library import Library
from .batch import BatchService
from .preview import PreviewError, PreviewService
from .settings import ModelSource
from .pipelines import CATALOG, MESH_EXT, IMAGE_EXT, VIDEO_EXT, classify
from .settings import SettingsStore

SERVABLE_EXT = set(MESH_EXT + IMAGE_EXT + VIDEO_EXT) | {
    ".splat", ".spz", ".ksplat", ".sog", ".bin", ".mtl", ".json", ".py", ".step", ".stp", ".txt", ".log",
    ".csv", ".gif", ".svg", ".dae", ".3mf", ".ktx2", ".tga", ".md", ".mp3", ".wav", ".ogg", ".m4a", ".opus", ".flac",
    ".lrc", ".srt", ".vtt", ".bvh"}
# Files that could run script if opened directly get a sandbox (an SVG from elsewhere must not reach the API).
SANDBOXED_EXT = {".svg"}


@dataclass
class Context:
    paths: AppPaths
    store: SettingsStore
    envs: EnvManager
    models: ModelManager
    engine: Engine
    manifests: dict[str, BackendManifest]
    bus: EventBus
    token: str
    adapters_dir: Path
    previews: PreviewService | None = None
    library: Library | None = None
    batch: BatchService | None = None


def build_context(data_dir: Path, adapters_dir: Path, token: str, uv: str | None = None,
                  start_engine: bool = True) -> Context:
    # absolute paths: adapters run with their step folder as working directory
    data_dir = Path(data_dir).expanduser().absolute()
    adapters_dir = Path(adapters_dir).expanduser().absolute()
    paths = AppPaths(data_dir)
    paths.root.mkdir(parents=True, exist_ok=True)
    store = SettingsStore(paths)
    if store.settings.storage_dir:
        paths.storage_root = Path(store.settings.storage_dir)
    paths.ensure()
    envs = EnvManager(paths, store, uv=uv)
    manifests = load_manifests()
    models = ModelManager(paths, store, envs, adapters_dir)
    try:
        models.repair_refs(manifests)
    except Exception:  # pragma: no cover - never block start-up on cache housekeeping
        pass
    bus = EventBus()
    engine = Engine(paths, store, envs, models, manifests, adapters_dir, bus, pipelines=CATALOG)
    if start_engine:
        engine.start()
    previews = PreviewService(paths, envs, manifests, adapters_dir)
    library = Library(paths)
    engine.spec_extras = lambda job: spec_extras(library, engine, job)
    batch = BatchService(paths, engine, interval=float(os.environ.get("OPENLIFT_BATCH_INTERVAL") or 10))
    if start_engine:
        batch.start()
    return Context(paths, store, envs, models, engine, manifests, bus, token, adapters_dir, previews, library, batch)


def spec_extras(library: Library, engine: Engine, job) -> dict:
    """Context for adapters: the app version, Viewer annotations of the inputs, what OpenLift knows about
    each input (kind, label, up axis — from the job that made it) and, for archiving, those jobs' records."""
    paths: list[str] = []
    for v in (job.inputs or {}).values():
        for it in (v if isinstance(v, list) else [v]):
            if it:
                paths.append(str(it))
    meta: dict = {}
    sources: dict = {}
    if paths:
        wanted = set(paths)
        for j in engine.list():
            if j.get("kind") != "pipeline" or j.get("id") == job.id:
                continue
            for a in j.get("artifacts") or []:
                ap = a.get("path")
                if ap in wanted:
                    meta[ap] = {k: a[k] for k in ("kind", "label", "up", "inside", "eye") if a.get(k)}
                    sources[j["id"]] = j
    out = {"app_version": __version__, "annotations": library.annotations_for(paths), "input_meta": meta}
    if job.pipeline in ("archive",):
        keep = ("id", "title", "pipeline", "status", "created", "started", "ended", "inputs", "params", "steps",
                "warnings", "provenance", "job_dir")
        out["source_jobs"] = [{k: j.get(k) for k in keep} for j in sources.values()]
    return out


def vram_fit(m: BackendManifest, gpus: list[system.GPU], gpu_index: int) -> dict:
    if not m.requires_gpu:
        return {"state": "ok", "label": "CPU"}
    gpu = next((g for g in gpus if g.index == gpu_index), gpus[0] if gpus else None)
    if gpu is None:
        return {"state": "no_gpu", "label": "Needs an NVIDIA GPU"}
    vram = gpu.memory_mb / 1024
    if m.min_vram_gb and vram + 0.5 < m.min_vram_gb:
        return {"state": "too_small", "label": f"Needs ≥{m.min_vram_gb:g} GB VRAM ({vram:.0f} GB found)"}
    if m.recommended_vram_gb and vram + 0.5 < m.recommended_vram_gb:
        return {"state": "tight", "label": f"Runs in reduced settings ({vram:.0f} of {m.recommended_vram_gb:g} GB recommended)"}
    return {"state": "ok", "label": f"Fits ({vram:.0f} GB)"}


def create_app(ctx: Context, ui_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="OpenLift Studio worker", version=__version__, docs_url="/api/docs", redoc_url=None,
                  openapi_url="/api/openapi.json")
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^(tauri://localhost|https?://tauri\.localhost|https?://(localhost|127\.0\.0\.1)(:\d+)?)$",
        allow_methods=["*"], allow_headers=["*"],
    )

    def auth(request: Request, token: str | None = Query(default=None)) -> None:
        supplied = request.headers.get("x-openlift-token") or token or ""
        if not hmac.compare_digest(supplied, ctx.token):
            raise HTTPException(status_code=401, detail="missing or invalid token")

    @app.exception_handler(StepError)
    async def _step_error(_: Request, exc: StepError):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/api/health")
    def health():
        return {"ok": True, "app": "openlift-studio", "version": __version__}

    # ------------------------------------------------------------------ system / settings
    @app.get("/api/system", dependencies=[Depends(auth)])
    def get_system():
        info = system.collect(ctx.paths.root, ctx.store.settings.cuda_home).to_dict()
        info.update({"data_dir": str(ctx.paths.root), "uv": ctx.envs.uv, "worker_version": __version__,
                     "worker_python": sys.version.split()[0],
                     "storage": storage.describe(ctx.paths, with_sizes=False)})
        return info

    def hw_profile(refresh: bool = False) -> dict:
        s = ctx.store.settings
        return hardware.profile(ctx.paths.root, ctx.paths.storage if ctx.paths.storage_available() else None,
                                s.gpu_index, s.cuda_home, refresh=refresh)

    @app.get("/api/system/profile", dependencies=[Depends(auth)])
    def get_profile(refresh: bool = False):
        return hw_profile(refresh)

    @app.post("/api/system/profile/ack", dependencies=[Depends(auth)])
    def ack_profile():
        hw_profile()
        hardware.acknowledge(ctx.paths.root)
        return hw_profile()

    @app.get("/api/system/stats", dependencies=[Depends(auth)])
    def get_stats():
        d = dict(hardware.stats(ctx.paths.storage if ctx.paths.storage_available() else None))
        jobs = ctx.engine.jobs.values()
        d["queue"] = {"running": sum(1 for j in jobs if j.status == "running"),
                      "queued": sum(1 for j in jobs if j.status == "queued")}
        return d

    # ------------------------------------------------------------------ asset library
    @app.get("/api/assets", dependencies=[Depends(auth)])
    def list_assets():
        return ctx.library.list(ctx.engine.list())

    @app.put("/api/assets/meta", dependencies=[Depends(auth)])
    def set_asset_meta(body: dict = Body(...)):
        tags = body.get("tags")
        if tags is not None and not isinstance(tags, list):
            raise HTTPException(400, "tags must be a list")
        try:
            return ctx.library.set_meta(str(body.get("key") or ""), body.get("favourite"), tags, body.get("note"))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/assets/add", dependencies=[Depends(auth)])
    def add_assets(body: dict = Body(...)):
        paths = body.get("paths") or []
        if not isinstance(paths, list) or not paths:
            raise HTTPException(400, "paths: a list of files is required")
        if not ctx.paths.storage_available():
            raise HTTPException(409, f"The storage folder {ctx.paths.storage} is not available.")
        try:
            return {"added": ctx.library.add_files([str(x) for x in paths])}
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.delete("/api/assets/added/{name}", dependencies=[Depends(auth)])
    def remove_added_asset(name: str):
        try:
            ctx.library.remove_added(name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    # ------------------------------------------------------------------ batch digitisation
    @app.get("/api/batch", dependencies=[Depends(auth)])
    def batch_status():
        return ctx.batch.status()

    @app.put("/api/batch/config", dependencies=[Depends(auth)])
    def batch_config(body: dict = Body(...)):
        try:
            ctx.batch.set_config(body)
        except (ValueError, StepError) as e:
            raise HTTPException(400, str(e))
        return ctx.batch.status()

    @app.post("/api/batch/scan", dependencies=[Depends(auth)])
    def batch_scan(body: dict = Body(default={})):
        res = ctx.batch.scan(now_ok=bool((body or {}).get("now")))
        if res.get("error"):
            raise HTTPException(409, res["error"])
        return ctx.batch.status()

    @app.post("/api/batch/objects/{name}/retry", dependencies=[Depends(auth)])
    def batch_retry(name: str):
        try:
            ctx.batch.retry(name)
        except KeyError:
            raise HTTPException(404, "unknown object")
        return ctx.batch.status()

    @app.delete("/api/batch/objects/{name}", dependencies=[Depends(auth)])
    def batch_forget(name: str):
        ctx.batch.forget(name)
        return ctx.batch.status()

    @app.get("/api/annotations", dependencies=[Depends(auth)])
    def get_annotations(path: str):
        return {"path": path, "data": ctx.library.get_annotations(path)}

    @app.put("/api/annotations", dependencies=[Depends(auth)])
    def put_annotations(body: dict = Body(...)):
        path = str(body.get("path") or "")
        if not path or not Path(path).is_absolute() or not Path(path).is_file():
            raise HTTPException(400, "path: an existing file is required")
        try:
            return {"path": path, "data": ctx.library.set_annotations(path, body.get("data") or {})}
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/thumbs", dependencies=[Depends(auth)])
    def save_thumb(body: dict = Body(...)):
        """Store a picture of a library item: by its key, or by its path (the viewer sends the path)."""
        key = str(body.get("key") or "")
        if not key and body.get("path"):
            key = ctx.library.key_for_path(str(body["path"]), ctx.engine.list()) or ""
        if not key:
            return {"thumb": None, "reason": "not in the library"}
        if body.get("only_if_missing") and ctx.library.has_thumb(key):
            return {"thumb": None, "reason": "exists"}
        try:
            return {"thumb": ctx.library.save_thumb(key, str(body.get("png") or ""))}
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e))

    # ------------------------------------------------------------------ storage folder
    @app.get("/api/storage", dependencies=[Depends(auth)])
    def get_storage(sizes: bool = True):
        d = storage.describe(ctx.paths, with_sizes=sizes)
        d["busy"] = ctx.engine.maintenance
        return d

    @app.post("/api/storage/check", dependencies=[Depends(auth)])
    def check_storage(body: dict = Body(...)):
        path = str(body.get("path") or "").strip()
        if not path:
            raise HTTPException(400, "path is required")
        try:
            return storage.plan(ctx.paths, path, include_jobs=bool(body.get("include_jobs", True)))
        except storage.StorageError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/storage/change", dependencies=[Depends(auth)])
    def change_storage(body: dict = Body(...)):
        path = str(body.get("path") or "").strip()
        mode = body.get("mode", "move")
        if not path or mode not in ("move", "fresh", "adopt"):
            raise HTTPException(400, "path and a mode of move, fresh or adopt are required")
        try:
            job = ctx.engine.submit_storage_change(path, mode=mode, include_jobs=bool(body.get("include_jobs", True)),
                                                   delete_old=bool(body.get("delete_old", False)))
        except storage.StorageError as e:
            raise HTTPException(400, str(e))
        return job.summary()

    @app.get("/api/settings", dependencies=[Depends(auth)])
    def get_settings():
        return ctx.store.public_view()

    @app.put("/api/settings", dependencies=[Depends(auth)])
    def put_settings(body: dict = Body(...)):
        body.pop("storage_dir", None)  # changed only by moving: POST /api/storage/change
        body.pop("model_sources", None)  # changed per model: PUT /api/backends/{b}/models/{m}/source
        token = body.pop("hf_token", None)
        if token is not None:
            ctx.store.set_hf_token(token)
        try:
            ctx.store.update(body)
        except Exception as e:
            raise HTTPException(400, str(e))
        ctx.bus.publish("settings", ctx.store.public_view())
        return ctx.store.public_view()

    # ------------------------------------------------------------------ backends / models
    def backend_view(m: BackendManifest, gpus, prof: dict | None = None) -> dict:
        d = m.model_dump(exclude={"steps", "verify"})
        d["status"] = ctx.envs.status(m)
        if prof is not None:
            d["compat"] = compat.evaluate(m, prof, installed=d["status"].get("state") in ("installed", "ready", "outdated"))
        d["licence_class"] = compat.licence_class(m)
        d["licence_label"] = compat.LICENCE_LABEL[d["licence_class"]]
        d["compute"] = compat.compute_of(m)
        if not m.external and not ctx.paths.storage_available():
            d["status"] = {"state": "storage_unavailable",
                           "reason": f"The storage folder {ctx.paths.storage} is not available (drive not connected?)."}
        d["fit"] = vram_fit(m, gpus, ctx.store.settings.gpu_index)
        d["models"] = [{**spec.model_dump(), "status": ctx.models.status(m, spec), "source": source_view(m, spec)}
                       for spec in m.models]
        for x in d["models"]:            # one copy on the disk can serve several engines
            other = ctx.manifests.get(str(x["status"].get("shared_with") or "").split("/")[0])
            if other is not None and other.id != m.id:
                x["status"]["shared"] = other.title
        d["step_titles"] = [s.title or s.type for s in m.steps]
        d["download_gb"] = round(sum(s.size_gb for s in m.models if s.required or s.default), 2)
        return d

    def source_view(m: BackendManifest, spec) -> dict:
        if spec.kind != "hf":
            return {"custom": False}
        src = ctx.models.source(m, spec)
        rec = ctx.models._state.get(ctx.models.key(m.id, spec.id)) or {}
        folder = (rec.get("source") or {}).get("folder") if rec.get("status") == "ready" else None
        return {**src, "imported_from": folder, "downloaded_from": rec.get("repo")}

    def model_or_404(backend_id: str, model_id: str):
        m = ctx.manifests.get(backend_id)
        spec = next((s for s in (m.models if m else []) if s.id == model_id), None)
        if spec is None:
            raise HTTPException(404, "unknown model")
        return m, spec

    @app.put("/api/backends/{backend_id}/models/{model_id}/source", dependencies=[Depends(auth)])
    def set_model_source(backend_id: str, model_id: str, body: dict = Body(...)):
        m, spec = model_or_404(backend_id, model_id)
        if spec.kind != "hf":
            raise HTTPException(400, f"{spec.title} is downloaded by {m.title} itself; its source cannot be changed.")
        try:
            src = ModelSource.model_validate({k: str(body.get(k) or "") for k in ("repo", "revision", "endpoint")})
        except Exception as e:
            errs = getattr(e, "errors", None)
            msg = "; ".join(str(x.get("msg", "")).removeprefix("Value error, ") for x in errs()) if errs else str(e)
            raise HTTPException(400, msg)
        if src.repo == (spec.repo or "") and src.revision in ("", spec.revision) and not src.endpoint:
            src = ModelSource()  # same as the default: nothing to keep
        ctx.store.set_model_source(ctx.models.key(m.id, spec.id), src)
        ctx.bus.publish("settings", ctx.store.public_view())
        ctx.bus.publish("backends.changed", {"backend": backend_id})
        return source_view(m, spec)

    @app.delete("/api/backends/{backend_id}/models/{model_id}/source", dependencies=[Depends(auth)])
    def reset_model_source(backend_id: str, model_id: str):
        m, spec = model_or_404(backend_id, model_id)
        ctx.store.set_model_source(ctx.models.key(m.id, spec.id), None)
        ctx.bus.publish("settings", ctx.store.public_view())
        ctx.bus.publish("backends.changed", {"backend": backend_id})
        return source_view(m, spec)

    @app.post("/api/backends/{backend_id}/models/{model_id}/import", dependencies=[Depends(auth)])
    def import_model(backend_id: str, model_id: str, body: dict = Body(...)):
        m, spec = model_or_404(backend_id, model_id)
        folder = str(body.get("path") or "").strip()
        if not folder or not Path(folder).expanduser().is_absolute():
            raise HTTPException(400, "an absolute folder path is required")
        if not ctx.paths.storage_available():
            raise HTTPException(409, f"The storage folder {ctx.paths.storage} is not available.")
        if ctx.engine.maintenance:
            raise HTTPException(409, "The storage folder is being moved; try again when that has finished.")
        try:
            r = ctx.models.import_folder(m, spec, folder)
        except ModelError as e:
            raise HTTPException(400, str(e))
        ctx.bus.publish("backends.changed", {"backend": backend_id})
        return {k: r[k] for k in ("path", "files", "bytes", "unmatched")}

    @app.get("/api/backends", dependencies=[Depends(auth)])
    def list_backends():
        gpus = system.detect_gpus()
        prof = hw_profile()
        return [backend_view(m, gpus, prof) for m in ctx.manifests.values()]

    @app.post("/api/backends/{backend_id}/install", dependencies=[Depends(auth)])
    def install_backend(backend_id: str, body: dict = Body(default={})):
        if backend_id not in ctx.manifests:
            raise HTTPException(404, "unknown backend")
        job = ctx.engine.submit_install(backend_id, body.get("models"), env=body.get("env", True))
        return job.summary()

    @app.post("/api/backends/{backend_id}/models/{model_id}/download", dependencies=[Depends(auth)])
    def download_model(backend_id: str, model_id: str):
        if backend_id not in ctx.manifests:
            raise HTTPException(404, "unknown backend")
        job = ctx.engine.submit_install(backend_id, [model_id], env=False)
        return job.summary()

    @app.delete("/api/backends/{backend_id}/models/{model_id}", dependencies=[Depends(auth)])
    def delete_model(backend_id: str, model_id: str):
        m = ctx.manifests[backend_id]
        ctx.models.remove(m, m.model(model_id))
        ctx.bus.publish("backends.changed", {"backend": backend_id})
        return {"ok": True}

    @app.post("/api/backends/{backend_id}/uninstall", dependencies=[Depends(auth)])
    def uninstall_backend(backend_id: str):
        m = ctx.manifests[backend_id]
        running = [j for j in ctx.engine.jobs.values() if j.status == "running"
                   and any(s.backend == backend_id for s in j.steps)]
        if running:
            raise HTTPException(409, "A running job uses this environment.")
        ctx.envs.uninstall(m)
        ctx.models.forget_backend(m)
        ctx.bus.publish("backends.changed", {"backend": backend_id})
        return {"ok": True}

    # ------------------------------------------------------------------ pipelines / jobs
    @app.get("/api/pipelines", dependencies=[Depends(auth)])
    def list_pipelines():
        out = []
        prof = hw_profile()
        ready = {bid for bid, models in {"acestep": ["acestep-main"]}.items() if not ctx.engine.missing([(bid, models)])}
        improve = set(ctx.store.settings.improve)
        for p in CATALOG.values():
            d = p.to_dict()
            for prm in d["params"]:
                if prm.get("auto_on") and prm["auto_on"] in ready:  # e.g. a film's music, once the song engine is there
                    prm["default"] = True
                if prm["id"] == "enhance" and p.id in improve:      # off until the user ticks it, then remembered
                    prm["default"] = True
            params = p.resolve_params({})
            d["missing"] = ctx.engine.missing_requirements(p.id, {}, params)
            verdicts = []
            for bid, _models in p.requirements({}, params):
                m = ctx.manifests.get(bid)
                if m is not None:
                    v = compat.evaluate(m, prof, installed=ctx.envs.status(m).get("state") in ("installed", "ready", "outdated"))
                    verdicts.append({**v, "engine": m.title})
            d["compat"] = compat.worst(verdicts)
            d["engines"] = [{"id": bid, "title": ctx.manifests[bid].title,
                             "licence_class": compat.licence_class(ctx.manifests[bid]),
                             "validation": ctx.manifests[bid].validation.model_dump()}
                            for bid in dict.fromkeys(b for b, _ in p.requirements({}, params)) if bid in ctx.manifests]
            out.append(d)
        return out

    @app.post("/api/pipelines/{pipeline_id}/check", dependencies=[Depends(auth)])
    def check_pipeline(pipeline_id: str, body: dict = Body(default={})):
        p = CATALOG.get(pipeline_id)
        if p is None:
            raise HTTPException(404, "unknown pipeline")
        params = p.resolve_params(body.get("params") or {})
        problems = []
        try:
            p.validate(body.get("inputs") or {}, params)
        except StepError as e:
            problems.append(str(e))
        return {"missing": ctx.engine.missing_requirements(pipeline_id, body.get("inputs") or {}, params),
                "problems": problems, "params": params}

    @app.post("/api/jobs", dependencies=[Depends(auth)])
    def create_job(body: dict = Body(...)):
        pid = body.get("pipeline")
        if pid not in CATALOG:
            raise HTTPException(404, "unknown pipeline")
        job = ctx.engine.submit_pipeline(pid, body.get("inputs") or {}, body.get("params") or {})
        return job.summary()

    @app.get("/api/jobs", dependencies=[Depends(auth)])
    def list_jobs():
        return ctx.engine.list()

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(auth)])
    def get_job(job_id: str):
        try:
            return ctx.engine.get(job_id).to_dict()
        except KeyError:
            raise HTTPException(404, "unknown job")

    @app.get("/api/jobs/{job_id}/log", dependencies=[Depends(auth)])
    def get_log(job_id: str, tail: int = 400):
        try:
            return {"log": ctx.engine.read_log(job_id, tail=max(10, min(tail, 5000)))}
        except KeyError:
            raise HTTPException(404, "unknown job")

    @app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(auth)])
    def cancel_job(job_id: str):
        return ctx.engine.cancel(job_id).summary()

    @app.post("/api/jobs/{job_id}/rerun", dependencies=[Depends(auth)])
    def rerun_job(job_id: str):
        return ctx.engine.rerun(job_id).summary()

    # ------------------------------------------------------------------ My voices
    @app.get("/api/voices", dependencies=[Depends(auth)])
    def voices_list():
        return voices.list_voices(ctx.paths)

    @app.patch("/api/voices/{vid}", dependencies=[Depends(auth)])
    def voices_update(vid: str, body: dict = Body(default={})):
        try:
            v = voices.update_voice(ctx.paths, vid, body)
        except KeyError:
            raise HTTPException(404, "unknown voice")
        ctx.bus.publish("voices.changed", {"id": vid})
        return v

    @app.delete("/api/voices/{vid}", dependencies=[Depends(auth)])
    def voices_delete(vid: str):
        try:
            voices.delete_voice(ctx.paths, vid)
        except KeyError:
            raise HTTPException(404, "unknown voice")
        ctx.bus.publish("voices.changed", {"id": vid})
        return {"ok": True}

    @app.post("/api/jobs/cleanup", dependencies=[Depends(auth)])
    def cleanup_jobs(body: dict = Body(default={})):
        """Jobs → Clean up: delete finished jobs in bulk ({"statuses": [...], "older_than_days": n,
        "dry_run": true} previews)."""
        return ctx.engine.cleanup(body.get("statuses"), body.get("older_than_days"), bool(body.get("dry_run")))

    @app.delete("/api/jobs/{job_id}", dependencies=[Depends(auth)])
    def delete_job(job_id: str, files: bool = True):
        try:
            ctx.engine.delete(job_id, remove_files=files)
        except KeyError:
            raise HTTPException(404, "unknown job")
        return {"ok": True}

    # ------------------------------------------------------------------ events (SSE)
    @app.get("/api/events", dependencies=[Depends(auth)])
    async def events(request: Request):
        q = ctx.bus.subscribe()

        async def gen():
            try:
                yield "retry: 2000\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=15)
                        yield f"data: {msg}\n\n"
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
            finally:
                ctx.bus.unsubscribe(q)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------ files
    @app.get("/api/files", dependencies=[Depends(auth)])
    def get_file(path: str):
        p = Path(path)
        if not p.is_absolute():
            raise HTTPException(400, "absolute path required")
        if p.suffix.lower() not in SERVABLE_EXT:
            raise HTTPException(403, f"file type {p.suffix} is not served")
        if not p.is_file():
            raise HTTPException(404, "not found")
        media = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        if p.suffix.lower() in (".ply", ".splat", ".spz", ".ksplat", ".sog", ".step", ".stp", ".stl", ".obj", ".glb"):
            media = "application/octet-stream"
        headers = {"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"}
        if p.suffix.lower() in SANDBOXED_EXT:
            headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; sandbox"
        return FileResponse(p, media_type=media, headers=headers)

    @app.get("/api/files/companions", dependencies=[Depends(auth)])
    def file_companions(path: str):
        """Files of the same name beside a song, narration or video that the Viewer shows with it: timed lyrics
        (.lrc), captions (.vtt, .srt) and how it was made (.json). Only those that exist, so nothing 404s."""
        p = Path(path)
        if not p.is_absolute():
            raise HTTPException(400, "absolute path required")
        return {ext.lstrip("."): str(p.with_suffix(ext)) for ext in (".lrc", ".vtt", ".srt", ".json")
                if p.with_suffix(ext).is_file()}

    @app.post("/api/preview", dependencies=[Depends(auth)])
    def make_preview(body: dict = Body(...)):
        """Convert a CAD (STEP/IGES/BREP) or USD/Blender/Alembic file to a cached .glb for the viewer."""
        try:
            return ctx.previews.convert(str(body.get("path") or ""))
        except PreviewError as e:
            raise HTTPException(e.status, e.message)

    @app.delete("/api/preview", dependencies=[Depends(auth)])
    def clear_previews():
        return {"removed": ctx.previews.clear()}

    @app.get("/api/fs/roots", dependencies=[Depends(auth)])
    def fs_roots():
        roots = [{"label": "Home", "path": str(Path.home())}, {"label": "OpenLift data", "path": str(ctx.paths.root)}]
        if ctx.paths.custom_storage and ctx.paths.storage_available():
            roots.append({"label": "OpenLift storage", "path": str(ctx.paths.storage)})
        if sys.platform == "win32":
            import string
            for letter in string.ascii_uppercase:
                d = Path(f"{letter}:/")
                if d.exists():
                    roots.append({"label": f"{letter}:", "path": str(d)})
        else:
            for base in (Path("/media") / os.environ.get("USER", ""), Path("/mnt"), Path("/run/media") / os.environ.get("USER", "")):
                if base.is_dir():
                    for d in sorted(base.iterdir()):
                        if d.is_dir():
                            roots.append({"label": d.name, "path": str(d)})
        return roots

    @app.get("/api/fs/list", dependencies=[Depends(auth)])
    def fs_list(path: str | None = None, show_hidden: bool = False):
        p = Path(path).expanduser() if path else Path.home()
        if not p.is_dir():
            raise HTTPException(404, "not a folder")
        entries = []
        try:
            for e in sorted(p.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower())):
                if not show_hidden and e.name.startswith("."):
                    continue
                try:
                    is_dir = e.is_dir()
                    entries.append({"name": e.name, "path": str(e), "is_dir": is_dir,
                                    "size": None if is_dir else e.stat().st_size,
                                    "kind": "folder" if is_dir else classify(e)})
                except OSError:
                    continue
                if len(entries) >= 3000:
                    break
        except PermissionError:
            raise HTTPException(403, "permission denied")
        return {"path": str(p), "parent": str(p.parent) if p.parent != p else None, "entries": entries}

    @app.post("/api/fs/reveal", dependencies=[Depends(auth)])
    def fs_reveal(body: dict = Body(...)):
        p = Path(body.get("path", ""))
        target = p if p.is_dir() else p.parent
        if not target.is_dir():
            raise HTTPException(404, "not found")
        if sys.platform == "win32":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"ok": True}

    def png_of(body: dict) -> bytes:
        data_url = str(body.get("data_url", ""))
        prefix = "data:image/png;base64,"
        if not data_url.startswith(prefix):
            raise HTTPException(400, "expected a PNG data URL")
        try:
            png = base64.b64decode(data_url[len(prefix):], validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(400, "invalid base64 data")
        if len(png) > 64 * 1024 * 1024 or not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise HTTPException(400, "not a PNG image (or larger than 64 MB)")
        return png

    @app.post("/api/painted", dependencies=[Depends(auth)])
    def save_painted(body: dict = Body(...)):
        """Keep the part somebody painted over a picture (white on black), as an input file for a job."""
        png = png_of(body)
        folder = ctx.paths.root / "painted"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"part-{hashlib.sha256(png).hexdigest()[:16]}.png"
        if not path.exists():
            path.write_bytes(png)
        return {"path": str(path)}

    @app.post("/api/screenshot", dependencies=[Depends(auth)])
    def save_screenshot(body: dict = Body(...)):
        """Save a viewer screenshot (PNG data URL) under <output>/screenshots; the name is ours, not the caller's."""
        png = png_of(body)
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(str(body.get("name", "view"))).stem)[:60] or "view"
        out_root = Path(ctx.store.settings.output_dir) if ctx.store.settings.output_dir else ctx.paths.results
        folder = out_root / "screenshots"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}.png"
        n = 1
        while path.exists():
            path = folder / f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}-{n}.png"
            n += 1
        path.write_bytes(png)
        return {"path": str(path)}

    # ------------------------------------------------------------------ UI (browser mode)
    if ui_dir and Path(ui_dir).is_dir():
        app.mount("/", StaticFiles(directory=str(ui_dir), html=True), name="ui")

    return app
