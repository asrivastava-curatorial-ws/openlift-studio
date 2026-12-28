"""Backend manifests: how to build each isolated environment and which models it needs.

A backend is one upstream project (or a small group of libraries) installed into
its own virtual environment, so that conflicting requirements (TRELLIS.2 wants
torch 2.6, the gsplat wheels want torch 2.4, cadrille pins transformers 4.50,
...) never meet. Manifests live in ``backends/*.json`` and are pure data.
"""

from __future__ import annotations

import hashlib
import json
from importlib import resources
from typing import Literal

from pydantic import BaseModel, Field


class When(BaseModel):
    """Condition for a step; every given field must match."""
    platform: list[str] | None = None          # linux / windows / macos
    torch_variant: list[str] | None = None     # cuda / cpu / pypi
    gpu_cc_min: float | None = None            # inclusive
    gpu_cc_max: float | None = None            # exclusive


class Step(BaseModel):
    type: Literal["torch", "pip", "git", "pip_local", "cuda_toolkit", "python", "run"]
    title: str = ""
    when: When | None = None
    env: dict[str, str] = Field(default_factory=dict)
    timeout_s: int | None = None
    optional: bool = False                      # a failure is logged and the installation goes on without it
    # torch
    torch: str | None = None
    torchvision: str | None = None
    torchaudio: str | None = None
    cuda: str = "cu124"
    # pip
    packages: list[str] = Field(default_factory=list)
    index_url: str | None = None
    find_links: str | None = None
    no_deps: bool = False
    no_build_isolation: bool = False
    extra_args: list[str] = Field(default_factory=list)
    # git
    url: str | None = None
    rev: str | None = None
    dest: str | None = None
    submodules: bool = False
    mirrors: dict[str, str] = Field(default_factory=dict)
    # pip_local
    path: str | None = None
    needs_cuda_toolkit: bool = False
    # python / run
    code: str | None = None
    args: list[str] = Field(default_factory=list)
    cwd: str | None = None
    # cuda_toolkit
    version: str | None = None
    pip_packages: list[str] = Field(default_factory=list)


class ModelSpec(BaseModel):
    id: str
    title: str
    kind: Literal["hf", "adapter", "url"] = "hf"
    repo: str | None = None
    revision: str = "main"
    allow_patterns: list[str] | None = None
    ignore_patterns: list[str] | None = None
    size_gb: float = 0.0
    license: str = ""
    gated: bool = False
    accept_url: str | None = None
    required: bool = True
    default: bool = True
    description: str = ""
    # kind == "adapter": prefetch script (in adapters/) executed inside the backend env
    adapter: str | None = None
    adapter_args: dict = Field(default_factory=dict)
    # kind == "url": one file from a project's own release page, checked against its SHA-256
    url: str | None = None
    filename: str | None = None
    sha256: str | None = None


class Upstream(BaseModel):
    name: str
    url: str
    version: str = ""
    license: str = ""


class Validation(BaseModel):
    """Where this engine was actually run end to end (the GPU smoke test), so the app can say
    "tested on this kind of PC" or "untested here" instead of guessing."""
    status: Literal["validated", "untested", "experimental"] = "untested"
    tiers: list[str] = Field(default_factory=list)      # hardware tiers it passed on (hardware.TIERS ids)
    hardware: str = ""                                   # e.g. "NVIDIA RTX A4000 16 GB · driver 580 · Kubuntu 24.04"
    date: str = ""
    runs: list[dict] = Field(default_factory=list)      # [{"what": "image → mesh", "seconds": 120}]
    notes: str = ""


LicenceClass = Literal["foss", "open-weight", "research-only", "non-commercial", "restricted", "unverified"]


class BackendManifest(BaseModel):
    id: str
    title: str
    summary: str
    category: str = "core"
    capabilities: list[str] = Field(default_factory=list)   # e.g. image-to-3d, text-to-cad
    compute: list[str] = Field(default_factory=list)        # cuda / rocm / xpu / cpu (empty: cuda if requires_gpu, else cpu)
    min_compute_capability: float | None = None
    min_ram_gb: float = 0
    recommended_ram_gb: float = 0
    offload_min_vram_gb: float | None = None   # runs on smaller GPUs by offloading to RAM (slower), down to this
    licence_class: LicenceClass | None = None
    validation: Validation = Field(default_factory=Validation)
    upstream: list[Upstream] = Field(default_factory=list)
    license: str = ""
    license_notes: str = ""
    non_commercial: bool = False
    platforms: list[str] = Field(default_factory=lambda: ["linux", "windows"])
    requires_gpu: bool = False
    min_vram_gb: float = 0
    recommended_vram_gb: float = 0
    python: str = "3.10"
    approx_install_gb: float = 0
    needs_cuda_toolkit: bool = False
    external: bool = False          # not installed by us (LichtFeld Studio)
    # Another engine this one builds on: its environment is a thin layer over the base's packages, so
    # nothing big is downloaded or compiled twice (Pixal3D over TRELLIS.2). Same Python version; list
    # every package this engine adds and install them with no_deps.
    base: str | None = None
    steps: list[Step] = Field(default_factory=list)
    models: list[ModelSpec] = Field(default_factory=list)
    verify: str | None = None
    # Small packages added to an already released recipe (e.g. one that a model's remote code imports).
    # Not part of the fingerprint: an installed environment gets them in seconds before its next job
    # instead of being rebuilt; a fresh install adds them after its steps.
    top_up: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def fingerprint(self, extra: dict | None = None) -> str:
        # fields added after 2.0 count only when a recipe uses them, so installed engines stay up to date
        steps = [{k: v for k, v in s.model_dump().items() if k != "optional" or v} for s in self.steps]
        payload = {"python": self.python, "steps": steps, "extra": extra or {}}
        if self.base:
            payload["base"] = self.base
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def model(self, model_id: str) -> ModelSpec:
        for m in self.models:
            if m.id == model_id:
                return m
        raise KeyError(f"{self.id}: unknown model {model_id!r}")


def load_manifests() -> dict[str, BackendManifest]:
    out: dict[str, BackendManifest] = {}
    pkg = resources.files("openlift_worker") / "backends"
    for entry in sorted(pkg.iterdir(), key=lambda p: p.name):
        if entry.name.endswith(".json"):
            m = BackendManifest.model_validate(json.loads(entry.read_text("utf-8")))
            if m.id in out:
                raise ValueError(f"duplicate backend id {m.id}")
            out[m.id] = m
    return out


def step_applies(step: Step, *, platform: str, torch_variant: str, gpu_cc: float | None) -> bool:
    w = step.when
    if w is None:
        return True
    if w.platform is not None and platform not in w.platform:
        return False
    if w.torch_variant is not None and torch_variant not in w.torch_variant:
        return False
    if w.gpu_cc_min is not None and (gpu_cc is None or gpu_cc < w.gpu_cc_min):
        return False
    if w.gpu_cc_max is not None and gpu_cc is not None and gpu_cc >= w.gpu_cc_max:
        return False
    return True
