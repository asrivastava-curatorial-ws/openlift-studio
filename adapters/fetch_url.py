"""Download a model file by URL once, check its SHA-256, and keep it under <storage>/models/<folder>/.

Used by every engine whose weights are single files outside Hugging Face (GitHub releases).

Environment: any (standard library only). Called by the model manager with
{"args": {"url": ..., "sha256": ..., "file": ..., "folder": ...}}. A file that is already there with the
right checksum (for example copied by hand from another PC) is kept and nothing is downloaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import _ol


def digest(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256(path: Path) -> str:
    return digest(path, "sha256")


def matches(path: Path, args: dict) -> bool:
    """True if the file has the published checksum (SHA-256, or MD5 where upstream only publishes that)."""
    if args.get("sha256"):
        return digest(path, "sha256") == args["sha256"].lower()
    if args.get("md5"):
        return digest(path, "md5") == args["md5"].lower()
    return True


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    a = spec.get("args") or {}
    root = Path(os.environ.get("OPENLIFT_MODELS") or ".")
    dest = root / a.get("folder", "downloads") / a["file"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and matches(dest, a):
        _ol.log(f"{dest.name} is already here ({dest})")
        _ol.progress(1.0, f"{dest.name} ready")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = a["url"]
    _ol.log(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "OpenLift-Studio"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total:
                    _ol.progress(got / total * 0.98, f"{dest.name}: {got / 1e6:.0f} / {total / 1e6:.0f} MB")
    except OSError as e:
        tmp.unlink(missing_ok=True)
        _ol.fail(f"Could not download {dest.name} ({e}). Download it in a browser from {url} and copy it to {dest}, "
                 "then press Download again: a file with the right checksum is used as it is.")
    if not matches(tmp, a):
        tmp.unlink(missing_ok=True)
        _ol.fail(f"{dest.name} arrived damaged (checksum mismatch). Try again.")
    os.replace(tmp, dest)
    _ol.log(f"{dest.name}: {dest.stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f}s")
    _ol.progress(1.0, f"{dest.name} ready")


if __name__ == "__main__":
    main()
