"""User settings (settings.json) and secrets (secrets.json, mode 0600)."""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .paths import AppPaths

TorchVariant = Literal["cuda", "cpu", "pypi"]

REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")
REVISION_RE = re.compile(r"^[\w][\w./-]{0,99}$")
URL_RE = re.compile(r"^https?://[^\s/]+(/\S*)?$")


class ModelSource(BaseModel):
    """Where one model's weights come from, when the user changed it (Engines → link button next to a weight file)."""
    repo: str = ""       # Hugging Face repo id; "" = the tool's own repo
    revision: str = ""   # branch, tag or commit; "" = the tool's own revision
    endpoint: str = ""   # Hugging Face compatible server; "" = Settings → Hugging Face mirror, else huggingface.co

    @field_validator("repo")
    @classmethod
    def _repo(cls, v: str) -> str:
        v = v.strip().strip("/")
        for prefix in ("https://huggingface.co/", "http://huggingface.co/", "huggingface.co/"):
            if v.lower().startswith(prefix):
                v = v[len(prefix):].split("/tree/")[0].strip("/")
        if v and not REPO_RE.match(v):
            raise ValueError("repository must look like owner/name")
        return v

    @field_validator("revision")
    @classmethod
    def _revision(cls, v: str) -> str:
        v = v.strip()
        if v and (not REVISION_RE.match(v) or ".." in v):
            raise ValueError("revision must be a branch, tag or commit")
        return v

    @field_validator("endpoint")
    @classmethod
    def _endpoint(cls, v: str) -> str:
        v = v.strip().rstrip("/")
        if v and not URL_RE.match(v):
            raise ValueError("server must be an http(s) address, e.g. https://hf-mirror.com")
        return v

    def is_set(self) -> bool:
        return bool(self.repo or self.revision or self.endpoint)


class Settings(BaseModel):
    # Where PyTorch wheels come from. "cuda" = official CUDA wheels
    # (<torch_index_base>/cu124), "cpu" = CPU-only wheels, "pypi" = plain PyPI
    # wheels (used by the test-suite and by machines that can only reach PyPI).
    torch_variant: TorchVariant = "cuda"
    torch_index_base: str = "https://download.pytorch.org/whl"
    # Optional PyPI mirror, e.g. a local devpi/bandersnatch. Empty = pypi.org.
    pypi_index_url: str = ""
    # Optional Hugging Face mirror endpoint, e.g. https://hf-mirror.com
    hf_endpoint: str = ""
    # Optional LichtFeld Studio executable (enables the LichtFeld engine).
    lichtfeld_path: str = ""
    # Optional CUDA toolkit root (folder containing bin/nvcc). Empty = auto.
    cuda_home: str = ""
    # No longer used (1.1.3): NVIDIA's pip packages ship ptxas but not nvcc, so a pip-only toolkit
    # cannot compile. Kept so settings files written by older versions still load.
    allow_private_cuda_toolkit: bool = True
    gpu_index: int = Field(default=0, ge=0, le=15)
    # Parallel compile jobs for CUDA extensions (0 = auto from CPU/RAM).
    max_build_jobs: int = Field(default=0, ge=0, le=64)
    # Default parent folder for job outputs (empty = <data>/jobs).
    output_dir: str = ""
    # Folder for tool environments, weights, caches and results; "" = the data folder.
    # Changed only through the storage move (it has to move what is already there).
    storage_dir: str = ""
    # Tools for which "Improve my prompt first, every time I start" was ticked. Empty = never unless asked.
    improve: list[str] = Field(default_factory=list)
    # Per-model download sources, keyed "<tool>/<model>" (Engines → link button next to a weight file).
    model_sources: dict[str, ModelSource] = Field(default_factory=dict)

    @field_validator("torch_index_base", "pypi_index_url", "hf_endpoint")
    @classmethod
    def _strip_slash(cls, v: str) -> str:
        return v.strip().rstrip("/")

    @field_validator("lichtfeld_path", "cuda_home", "output_dir", "storage_dir")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class Secrets(BaseModel):
    hf_token: str = ""


def _atomic_write(path: Path, text: str, mode: int | None = None) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    if mode is not None:
        try:
            os.chmod(tmp, mode)
        except OSError:
            pass
    os.replace(tmp, path)


class SettingsStore:
    def __init__(self, paths: AppPaths):
        self.paths = paths
        self._lock = threading.Lock()
        self.settings = self._load(paths.settings_file, Settings)
        self.secrets = self._load(paths.secrets_file, Secrets)

    @staticmethod
    def _load(path: Path, model):
        if path.exists():
            try:
                return model.model_validate(json.loads(path.read_text("utf-8")))
            except Exception:  # corrupt file: keep a backup, start fresh
                path.rename(path.with_suffix(".corrupt.json"))
        return model()

    def update(self, changes: dict) -> Settings:
        with self._lock:
            merged = self.settings.model_dump()
            merged.update({k: v for k, v in changes.items() if k in merged})
            self.settings = Settings.model_validate(merged)
            _atomic_write(self.paths.settings_file, self.settings.model_dump_json(indent=2))
            return self.settings

    def set_model_source(self, key: str, source: ModelSource | None) -> Settings:
        """Set (or with None / an empty source, reset) where one model downloads from."""
        with self._lock:
            sources = dict(self.settings.model_sources)
            if source is None or not source.is_set():
                sources.pop(key, None)
            else:
                sources[key] = source
            self.settings = self.settings.model_copy(update={"model_sources": sources})
            _atomic_write(self.paths.settings_file, self.settings.model_dump_json(indent=2))
            return self.settings

    def set_hf_token(self, token: str) -> None:
        with self._lock:
            self.secrets = Secrets(hf_token=token.strip())
            _atomic_write(self.paths.secrets_file, self.secrets.model_dump_json(), mode=0o600)

    @property
    def hf_token(self) -> str | None:
        return self.secrets.hf_token or os.environ.get("HF_TOKEN") or None

    def public_view(self) -> dict:
        d = self.settings.model_dump()
        d["hf_token_set"] = bool(self.hf_token)
        return d
