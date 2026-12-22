"""Filesystem layout of the OpenLift data directory."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from . import APP_ID


def default_data_dir() -> Path:
    """Per-user data directory (overridable with OPENLIFT_DATA_DIR)."""
    env = os.environ.get("OPENLIFT_DATA_DIR")
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / APP_ID
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_ID
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / APP_ID


@dataclass
class AppPaths:
    """Two roots: ``root`` (the data folder: settings, secrets, logs, the job index and the app's own
    runtime) and ``storage`` (everything big: tool environments, sources, Python runtimes, model
    weights, caches and, by default, job results). They are the same folder unless the user picks a
    storage folder in Settings (e.g. on another drive)."""

    root: Path
    storage_root: Path | None = None

    @property
    def storage(self) -> Path:
        return self.storage_root or self.root

    @property
    def custom_storage(self) -> bool:
        return self.storage_root is not None and self.storage_root != self.root

    def storage_available(self) -> bool:
        """False when a chosen storage folder is missing (e.g. its drive is not mounted)."""
        return self.storage.is_dir()

    @property
    def envs(self) -> Path:
        return self.storage / "envs"

    @property
    def src(self) -> Path:
        return self.storage / "src"

    @property
    def python(self) -> Path:
        """uv-managed Python runtimes used by the tool environments."""
        return self.storage / "python"

    @property
    def models(self) -> Path:
        return self.storage / "models"

    @property
    def hf_home(self) -> Path:
        return self.models / "huggingface"

    @property
    def hf_hub_cache(self) -> Path:
        return self.hf_home / "hub"

    @property
    def nunif_home(self) -> Path:
        return self.models / "nunif"

    @property
    def torch_home(self) -> Path:
        return self.models / "torch"

    @property
    def voices(self) -> Path:
        """My voices: cloned voices (a short reference recording, its transcript and the speaker's consent)."""
        return self.storage / "voices"

    @property
    def cache(self) -> Path:
        return self.storage / "cache"

    @property
    def jobs(self) -> Path:
        """Job index (always in the data folder). Job folders live here too unless placed elsewhere."""
        return self.root / "jobs"

    @property
    def results(self) -> Path:
        """Default folder for new job results: the storage folder when one is chosen."""
        return self.storage / "jobs" if self.custom_storage else self.jobs

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def settings_file(self) -> Path:
        return self.root / "settings.json"

    @property
    def secrets_file(self) -> Path:
        return self.root / "secrets.json"

    def ensure(self) -> "AppPaths":
        for p in (self.root, self.jobs, self.logs):
            p.mkdir(parents=True, exist_ok=True)
        # Never create a missing custom storage folder implicitly: if its drive is not mounted we
        # would silently fill the mount point on the system disk instead.
        if self.storage_available():
            for p in (self.envs, self.src, self.models, self.hf_hub_cache, self.nunif_home, self.torch_home,
                      self.cache, self.results):
                p.mkdir(parents=True, exist_ok=True)
        return self

    def env_dir(self, backend_id: str) -> Path:
        return self.envs / backend_id

    def env_python(self, backend_id: str) -> Path:
        d = self.env_dir(backend_id)
        if sys.platform == "win32":
            return d / "Scripts" / "python.exe"
        return d / "bin" / "python"

    def backend_src(self, backend_id: str) -> Path:
        return self.src / backend_id


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False
