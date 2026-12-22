"""My voices: the library of cloned voices.

Audio → Clone a voice (adapters/voice_clone.py) writes <storage>/voices/<id>/:
  reference.wav  a clean 6–15 s cut of the person speaking (24 kHz mono)
  voice.json     name, language, the reference's transcript and the speaker's consent
Narration in a cloned voice (adapters/tts.py) and the voice changer (adapters/voice_convert.py) read it.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from .paths import AppPaths

ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,79}$")
EDITABLE = ("name", "description")


def _read(folder: Path) -> dict | None:
    try:
        meta = json.loads((folder / "voice.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None
    ref = folder / "reference.wav"
    if not isinstance(meta, dict) or not ref.is_file():
        return None
    meta.update({"id": folder.name, "path": str(folder), "reference": str(ref)})
    return meta


def list_voices(paths: AppPaths) -> list[dict]:
    root = paths.voices
    if not root.is_dir():
        return []
    found = [v for d in root.iterdir() if d.is_dir() and ID_RE.match(d.name) and (v := _read(d))]
    return sorted(found, key=lambda v: v.get("created", 0), reverse=True)


def get_voice(paths: AppPaths, vid: str) -> dict | None:
    if not ID_RE.match(vid or ""):
        return None
    d = paths.voices / vid
    return _read(d) if d.is_dir() else None


def update_voice(paths: AppPaths, vid: str, changes: dict) -> dict:
    v = get_voice(paths, vid)
    if v is None:
        raise KeyError(vid)
    f = Path(v["path"]) / "voice.json"
    meta = json.loads(f.read_text("utf-8"))
    for k in EDITABLE:
        if k in changes and isinstance(changes[k], str):
            meta[k] = changes[k].strip()[:200] or meta.get(k, "")
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=1, ensure_ascii=False), "utf-8")
    tmp.replace(f)
    return get_voice(paths, vid)  # type: ignore[return-value]


def delete_voice(paths: AppPaths, vid: str) -> None:
    v = get_voice(paths, vid)
    if v is None:
        raise KeyError(vid)
    shutil.rmtree(v["path"], ignore_errors=True)
