"""Download one Hugging Face repo snapshot into the shared cache, reporting progress.

Runs as a child process of the worker (see ModelManager._download_hf) so a
download can be cancelled by killing it. Prints JSON lines on stdout.
The token is read from the HF_TOKEN environment variable, never from argv.
"""

from __future__ import annotations

import fnmatch
import json
import os
import sys
import threading
import time
from pathlib import Path


def emit(obj: dict) -> None:
    sys.stdout.write("@@OL " + json.dumps(obj) + "\n")
    sys.stdout.flush()


def repo_folder(cache_dir: str, repo: str, repo_type: str = "model") -> Path:
    return Path(cache_dir) / f"{repo_type}s--{repo.replace('/', '--')}"


def blob_bytes(folder: Path) -> int:
    total = 0
    blobs = folder / "blobs"
    if blobs.exists():
        for f in blobs.iterdir():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def matches(name: str, patterns: list[str] | None) -> bool:
    if not patterns:
        return True
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def main() -> int:
    args = json.loads(sys.argv[1])
    repo = args["repo"]
    revision = args.get("revision") or "main"
    allow = args.get("allow_patterns") or None
    ignore = args.get("ignore_patterns") or None
    cache_dir = args["cache_dir"]
    endpoint = args.get("endpoint") or None
    token = os.environ.get("HF_TOKEN") or None

    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, HfHubHTTPError

    api = HfApi(endpoint=endpoint, token=token)
    try:
        info = api.model_info(repo, revision=revision, files_metadata=True)
    except GatedRepoError:
        emit({"type": "error", "code": "gated",
              "message": f"{repo} is gated. Open https://huggingface.co/{repo}, accept its licence with your account, "
                         "then add a Hugging Face access token in Settings."})
        return 3
    except RepositoryNotFoundError:
        emit({"type": "error", "code": "not_found",
              "message": f"{repo} was not found (or needs a token with access to it)."})
        return 4
    except HfHubHTTPError as e:
        emit({"type": "error", "code": "http", "message": f"Hugging Face request failed: {e}"})
        return 5
    except Exception as e:  # network down, DNS, proxy...
        emit({"type": "error", "code": "network", "message": f"Could not reach Hugging Face: {e}"})
        return 6

    files = [s for s in (info.siblings or []) if matches(s.rfilename, allow) and not (ignore and matches(s.rfilename, ignore))]
    total = sum((s.size or 0) for s in files)
    commit = info.sha or revision
    if allow and not files:
        emit({"type": "error", "code": "no_files", "message": f"No files in {repo} match {allow}"})
        return 7
    folder = repo_folder(cache_dir, repo)
    emit({"type": "meta", "total_bytes": total, "files": len(files), "commit": commit})

    stop = threading.Event()

    def poll() -> None:
        last = -1
        while not stop.wait(0.7):
            done = blob_bytes(folder)
            if done != last:
                last = done
                emit({"type": "progress", "done_bytes": min(done, total) if total else done, "total_bytes": total})

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    try:
        path = snapshot_download(repo, revision=commit, allow_patterns=allow, ignore_patterns=ignore, cache_dir=cache_dir,
                                 token=token, endpoint=endpoint)
    except GatedRepoError:
        stop.set()
        emit({"type": "error", "code": "gated",
              "message": f"{repo} is gated. Open https://huggingface.co/{repo}, accept its licence with your "
                         "account, then save a read token in Settings → Hugging Face token and retry."})
        return 3
    except Exception as e:
        stop.set()
        emit({"type": "error", "code": "download", "message": f"Download failed: {e}"})
        return 8
    stop.set()
    t.join(timeout=2)
    missing = [s.rfilename for s in files if not (Path(path) / s.rfilename).exists()]
    if missing:
        emit({"type": "error", "code": "incomplete", "message": f"Missing after download: {missing[:5]}"})
        return 9
    emit({"type": "done", "path": path, "commit": commit, "total_bytes": total, "time": time.time()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
