"""Subprocess helpers: line streaming (\\n and \\r aware), cancellation, tree kill."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, Sequence


class Cancelled(Exception):
    """Raised when the user cancelled the running task."""


class ProcessFailed(Exception):
    def __init__(self, cmd: Sequence[str], code: int, tail: list[str] | None = None,
                 errors: list[str] | None = None):
        self.cmd = list(cmd)
        self.code = code
        self.tail = tail or []
        self.errors = errors or []
        msg = f"command failed with exit code {code}: {' '.join(map(str, cmd[:6]))}{' ...' if len(cmd) > 6 else ''}"
        if self.errors:   # e.g. the first compiler errors, which scroll far above the end of a long build log
            msg += "\nFirst errors:\n" + "\n".join(self.errors[:8])
        if self.tail:
            msg += ("\nLast output:\n" if self.errors else "\n") + "\n".join(self.tail[-15:])
        super().__init__(msg)


ERROR_LINE = re.compile(r"(?:^|[\s)])(?:fatal )?error(?: [A-Z]+\d+)?:|^FAILED:|\bnvcc fatal\b", re.I)


def error_lines(lines: Sequence[str], limit: int = 8) -> list[str]:
    """The first distinct lines of a build log that report an error (compiler, ninja, uv)."""
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        if re.fullmatch(r"FAILED: \[code=\d+\]", s):   # ninja's marker; the compiler's own error follows
            continue
        if s and ERROR_LINE.search(s) and s not in out:
            out.append(s[:300])
            if len(out) >= limit:
                break
    return out


def terminate_tree(proc: subprocess.Popen, grace: float = 6.0) -> None:
    """Terminate a process and all of its children (best effort, cross-platform)."""
    if proc.poll() is not None:
        return
    try:
        import psutil
        try:
            parent = psutil.Process(proc.pid)
            children = parent.children(recursive=True)
        except psutil.NoSuchProcess:
            return
        procs = children + [parent]
        if sys.platform != "win32":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        for p in procs:
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(procs, timeout=grace)
        for p in alive:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
    except ImportError:  # pragma: no cover - psutil is a hard dependency
        proc.kill()
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        proc.kill()


def popen_kwargs() -> dict:
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {"start_new_session": True}


def run_streaming(
    cmd: Sequence[str],
    *,
    on_line: Callable[[str, bool], None],
    cwd: str | os.PathLike | None = None,
    env: dict[str, str] | None = None,
    cancel_event: threading.Event | None = None,
    timeout: float | None = None,
    on_start: Callable[[subprocess.Popen], None] | None = None,
) -> int:
    """Run ``cmd``, calling ``on_line(text, is_carriage_return)`` for every output line.

    stdout and stderr are merged. Lines terminated by ``\\r`` (progress bars) are
    reported with ``is_carriage_return=True`` so callers can treat them as transient.
    Raises :class:`Cancelled` if ``cancel_event`` is set while running.
    """
    proc = subprocess.Popen(
        [str(c) for c in cmd], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0, **popen_kwargs(),
    )
    if on_start:
        on_start(proc)

    def reader() -> None:
        assert proc.stdout is not None
        buf = b""
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            buf += chunk
            while True:
                i_n = buf.find(b"\n")
                i_r = buf.find(b"\r")
                if i_n < 0 and i_r < 0:
                    break
                if i_r >= 0 and (i_n < 0 or i_r < i_n):
                    # "\r\n" is a normal newline
                    if i_r + 1 < len(buf) and buf[i_r + 1:i_r + 2] == b"\n":
                        line, buf, cr = buf[:i_r], buf[i_r + 2:], False
                    elif i_r + 1 == len(buf):
                        break  # wait: might be the first half of \r\n
                    else:
                        line, buf, cr = buf[:i_r], buf[i_r + 1:], True
                else:
                    line, buf, cr = buf[:i_n], buf[i_n + 1:], False
                text = line.decode("utf-8", errors="replace")
                if text.strip():
                    try:
                        on_line(text, cr)
                    except Exception:  # never let a callback kill the reader
                        pass
        if buf.strip():
            try:
                on_line(buf.rstrip(b"\r").decode("utf-8", errors="replace"), False)
            except Exception:
                pass

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    start = time.monotonic()
    try:
        while True:
            try:
                code = proc.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                pass
            if cancel_event is not None and cancel_event.is_set():
                terminate_tree(proc)
                t.join(timeout=5)
                raise Cancelled()
            if timeout is not None and time.monotonic() - start > timeout:
                terminate_tree(proc)
                t.join(timeout=5)
                raise TimeoutError(f"timed out after {timeout:.0f}s: {cmd[0]}")
    except BaseException:
        if proc.poll() is None:
            terminate_tree(proc)
        raise
    t.join(timeout=10)
    return code
