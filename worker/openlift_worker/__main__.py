"""Command line entry point.

    python -m openlift_worker serve [--port 0] [--ui-dir ui/dist] [--open]
    python -m openlift_worker backends
    python -m openlift_worker install gsplat
    python -m openlift_worker run photos_to_splat --input media=/path/to/photos --param quality=preview
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

from . import __version__
from .paths import default_data_dir


def default_adapters_dir() -> Path:
    env = os.environ.get("OPENLIFT_ADAPTERS")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    for cand in (here.parent.parent / "adapters", here.parent / "adapters", here / "adapters"):
        if cand.is_dir():
            return cand
    return here.parent.parent / "adapters"


def _watch_parent(ppid: int, on_exit) -> None:
    import psutil

    def loop():
        while True:
            time.sleep(2)
            if not psutil.pid_exists(ppid):
                on_exit()
    threading.Thread(target=loop, daemon=True).start()


def _watch_stdin(on_exit) -> None:
    def loop():
        try:
            while sys.stdin.read(1024):
                pass
        except Exception:
            pass
        on_exit()
    threading.Thread(target=loop, daemon=True).start()


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from .server import build_context, create_app

    token = args.token or os.environ.get("OPENLIFT_TOKEN") or secrets.token_urlsafe(32)
    ctx = build_context(Path(args.data_dir), Path(args.adapters_dir), token, uv=args.uv)
    app = create_app(ctx, ui_dir=Path(args.ui_dir) if args.ui_dir else None)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.host, args.port))
    sock.listen(128)
    port = sock.getsockname()[1]
    url = f"http://{args.host}:{port}"

    def shutdown(*_):
        try:
            ctx.engine.shutdown(timeout=8)
        finally:
            os._exit(0)

    if args.parent_pid:
        _watch_parent(args.parent_pid, shutdown)
    if args.exit_on_stdin_eof:
        _watch_stdin(shutdown)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, shutdown)
        except (ValueError, OSError):
            pass

    ready = {"url": url, "token": token, "pid": os.getpid(), "version": __version__, "data_dir": str(ctx.paths.root)}
    print("OPENLIFT_READY " + json.dumps(ready), flush=True)
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(f"{url}/#token={token}")).start()
    config = uvicorn.Config(app, log_level="warning", access_log=False, timeout_keep_alive=30)
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # we handle signals ourselves
    server.run(sockets=[sock])
    shutdown()
    return 0


def _local_ctx(args):
    from .server import build_context
    return build_context(Path(args.data_dir), Path(args.adapters_dir), token="cli", uv=args.uv)


def _follow(ctx, job_id: str) -> int:
    last = ""
    while True:
        job = ctx.engine.get(job_id)
        line = f"[{job.progress * 100:5.1f}%] {job.status:9s} {job.message}"
        if line != last:
            print(line, flush=True)
            last = line
        if job.status in ("succeeded", "failed", "cancelled", "interrupted"):
            if job.error:
                print(job.error, file=sys.stderr)
                print(f"full log: {Path(job.job_dir) / 'log.txt'}", file=sys.stderr)
            for a in job.artifacts:
                print(f"  -> {a.get('kind')}: {a.get('path')}")
            return 0 if job.status == "succeeded" else 1
        time.sleep(0.5)


def cmd_backends(args) -> int:
    ctx = _local_ctx(args)
    for m in ctx.manifests.values():
        st = ctx.envs.status(m)
        models = ", ".join(f"{s.id}={ctx.models.status(m, s)['state']}" for s in m.models) or "-"
        print(f"{m.id:12s} {st['state']:14s} {m.title}\n{'':27s}models: {models}")
    return 0


def cmd_install(args) -> int:
    ctx = _local_ctx(args)
    try:
        job = ctx.engine.submit_install(args.backend, args.models or None, env=not args.models_only)
    except Exception as e:
        print(e, file=sys.stderr)
        return 2
    print(f"job {job.id} -> {job.job_dir}")
    return _follow(ctx, job.id)


def _kv(items: list[str]) -> dict:
    out: dict = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"expected key=value, got {it}")
        k, v = it.split("=", 1)
        if k in out:
            out[k] = out[k] if isinstance(out[k], list) else [out[k]]
            out[k].append(v)
        else:
            out[k] = v
    return out


def cmd_run(args) -> int:
    from .pipelines import CATALOG
    ctx = _local_ctx(args)
    p = CATALOG[args.pipeline]
    inputs = _kv(args.input)
    for spec in p.inputs:
        if spec.multiple and spec.id in inputs and not isinstance(inputs[spec.id], list):
            inputs[spec.id] = [inputs[spec.id]]
    try:
        job = ctx.engine.submit_pipeline(args.pipeline, inputs, _kv(args.param))
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"job {job.id} -> {job.job_dir}")
    return _follow(ctx, job.id)


def cmd_pipelines(args) -> int:
    from .pipelines import CATALOG
    for p in CATALOG.values():
        print(f"{p.id:18s} {p.title}")
        for prm in p.params:
            print(f"    {prm.id:22s} {prm.type:7s} default={prm.default!r}")
    return 0


def cmd_storage(args) -> int:
    from . import storage
    ctx = _local_ctx(args)
    if not args.move_to:
        d = storage.describe(ctx.paths)
        print(f"storage folder: {d['path']}{'' if d['custom'] else '  (default: the data folder)'}")
        if not d["available"]:
            print("  NOT AVAILABLE (drive not connected?)")
            return 1
        for k, v in d["usage"].items():
            print(f"  {storage.CATEGORY_TITLES[k]:18s} {storage.fmt_bytes(v):>10s}")
        print(f"  {'free there':18s} {storage.fmt_bytes(d['free_bytes']):>10s}")
        return 0
    mode = "fresh" if args.fresh else "move"
    try:
        p = storage.plan(ctx.paths, args.move_to, include_jobs=not args.no_jobs)
        if p["problems"]:
            print("\n".join(p["problems"]), file=sys.stderr)
            return 2
        print(f"{'use existing' if p['adopt'] else mode}: {p['current']} -> {p['target']} "
              f"({storage.fmt_bytes(p['move_bytes'])}, {storage.fmt_bytes(p['copy_bytes'])} to copy, "
              f"{storage.fmt_bytes(p['free_bytes'])} free)")
        job = ctx.engine.submit_storage_change(args.move_to, mode=mode, include_jobs=not args.no_jobs,
                                               delete_old=args.delete_old)
    except Exception as e:
        print(e, file=sys.stderr)
        return 2
    code = _follow(ctx, job.id)
    for w in ctx.engine.get(job.id).warnings:
        print("note:", w)
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="openlift-worker", description=f"OpenLift Studio worker {__version__}")
    ap.add_argument("--data-dir", default=str(default_data_dir()))
    ap.add_argument("--adapters-dir", default=str(default_adapters_dir()))
    ap.add_argument("--uv", default=None, help="path to the uv executable")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--token", default=None)
    s.add_argument("--ui-dir", default=None)
    s.add_argument("--open", action="store_true")
    s.add_argument("--parent-pid", type=int, default=0)
    s.add_argument("--exit-on-stdin-eof", action="store_true")
    s.set_defaults(fn=cmd_serve)
    sub.add_parser("backends").set_defaults(fn=cmd_backends)
    sub.add_parser("pipelines").set_defaults(fn=cmd_pipelines)
    i = sub.add_parser("install")
    i.add_argument("backend")
    i.add_argument("--models", nargs="*")
    i.add_argument("--models-only", action="store_true")
    i.set_defaults(fn=cmd_install)
    r = sub.add_parser("run")
    r.add_argument("pipeline")
    r.add_argument("--input", "-i", action="append", default=[])
    r.add_argument("--param", "-p", action="append", default=[])
    r.set_defaults(fn=cmd_run)
    st = sub.add_parser("storage", help="show or move the storage folder (tools, weights, caches, results)")
    st.add_argument("--move-to", metavar="FOLDER", help="move everything to FOLDER (e.g. on another drive)")
    st.add_argument("--fresh", action="store_true", help="start empty in FOLDER instead of moving")
    st.add_argument("--delete-old", action="store_true", help="with --fresh: delete the old tools and weights")
    st.add_argument("--no-jobs", action="store_true", help="leave existing job results where they are")
    st.set_defaults(fn=cmd_storage)
    args = ap.parse_args(argv)
    if args.host if hasattr(args, "host") else False:
        if args.host not in ("127.0.0.1", "localhost", "::1"):
            print("warning: binding to a non-loopback address exposes the worker on your network", file=sys.stderr)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
