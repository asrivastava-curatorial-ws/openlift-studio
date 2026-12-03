"""Hardware / toolchain detection (GPU, CUDA toolkit, compilers, disk)."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass
class GPU:
    index: int
    name: str
    memory_mb: int
    compute_capability: float
    driver: str


@dataclass
class SystemInfo:
    os: str
    os_release: str
    arch: str
    python: str
    cpu_count: int
    ram_gb: float
    gpus: list[GPU] = field(default_factory=list)
    nvcc: dict | None = None
    gcc: str | None = None
    ffmpeg: str | None = None
    git: str | None = None
    disk_free_gb: float | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["platform"] = platform_key()
        return d


def platform_key() -> str:
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return sys.platform


def _run(cmd: list[str], timeout: float = 10) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return r.stdout


def detect_gpus() -> list[GPU]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    out = _run([exe, "--query-gpu=index,name,memory.total,compute_cap,driver_version",
                "--format=csv,noheader,nounits"])
    gpus: list[GPU] = []
    if not out:
        return gpus
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            gpus.append(GPU(index=int(parts[0]), name=parts[1], memory_mb=int(float(parts[2])),
                            compute_capability=float(parts[3]), driver=parts[4]))
        except ValueError:
            continue
    return gpus


def nvcc_version(nvcc: str | Path) -> str | None:
    out = _run([str(nvcc), "--version"])
    if not out:
        return None
    m = re.search(r"release (\d+\.\d+)", out)
    return m.group(1) if m else None


def list_system_cudas(cuda_home_override: str = "") -> list[dict]:
    """Every CUDA toolkit found, in search order: [{'cuda_home', 'nvcc', 'version'}]."""
    candidates: list[Path] = []
    if cuda_home_override:
        candidates.append(Path(cuda_home_override))
    for var in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(var):
            candidates.append(Path(os.environ[var]))
    which = shutil.which("nvcc")
    if which:
        candidates.append(Path(which).resolve().parent.parent)
    if sys.platform.startswith("linux"):
        candidates.append(Path("/usr/local/cuda"))
        candidates.extend(sorted(Path("/usr/local").glob("cuda-12*"), reverse=True))
    elif sys.platform == "win32":
        base = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if base.exists():
            candidates.extend(sorted(base.glob("v12*"), reverse=True))
    found: list[dict] = []
    seen: set[str] = set()
    for c in candidates:
        nvcc = c / "bin" / ("nvcc.exe" if sys.platform == "win32" else "nvcc")
        try:
            key = str(nvcc.resolve())
        except OSError:
            continue
        if key in seen or not nvcc.exists():
            continue
        seen.add(key)
        ver = nvcc_version(nvcc)
        if ver:
            found.append({"cuda_home": str(c), "nvcc": str(nvcc), "version": ver})
    return found


def _version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:2])


def cuda_meets(version: str, minimum: str) -> bool:
    """Same major version as ``minimum`` and not older (12.0 does not meet 12.4; 13.x does not either)."""
    have, want = _version_tuple(version), _version_tuple(minimum)
    if not have or not want or have[0] != want[0]:
        return False
    return have >= want


def find_system_cuda(cuda_home_override: str = "", min_version: str | None = None) -> dict | None:
    """The CUDA toolkit to use: the one set in Settings if it qualifies, otherwise the newest one found
    that meets ``min_version`` (any version when no minimum is given)."""
    found = list_system_cudas(cuda_home_override)
    ok = [f for f in found if min_version is None or cuda_meets(f["version"], min_version)]
    if not ok:
        return None
    if cuda_home_override:
        for f in ok:
            if Path(f["cuda_home"]) == Path(cuda_home_override):
                return f
    return max(ok, key=lambda f: _version_tuple(f["version"]))


def gcc_version() -> str | None:
    exe = shutil.which("gcc")
    if not exe:
        return None
    out = _run([exe, "-dumpfullversion"]) or _run([exe, "-dumpversion"])
    return out.strip() if out else None


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def ram_gb() -> float:
    try:
        import psutil
        return round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:
        return 0.0


def disk_free_gb(path: Path) -> float | None:
    try:
        return round(shutil.disk_usage(path).free / 1024**3, 1)
    except OSError:
        return None


@lru_cache(maxsize=1)
def _static_info() -> tuple:
    return (platform.system(), platform.release(), platform.machine(), platform.python_version(),
            os.cpu_count() or 1, ram_gb())


def collect(data_dir: Path, cuda_home_override: str = "") -> SystemInfo:
    osname, rel, arch, py, cpus, ram = _static_info()
    return SystemInfo(
        os=osname, os_release=rel, arch=arch, python=py, cpu_count=cpus, ram_gb=ram,
        gpus=detect_gpus(), nvcc=find_system_cuda(cuda_home_override), gcc=gcc_version(),
        ffmpeg=ffmpeg_path(), git=shutil.which("git"), disk_free_gb=disk_free_gb(data_dir),
    )


def auto_build_jobs(requested: int = 0) -> int:
    """Parallel CUDA compile jobs: nvcc needs ~2.5 GB RAM per job."""
    if requested > 0:
        return requested
    cpus = os.cpu_count() or 1
    ram = ram_gb() or 8
    return max(1, min(cpus, int(ram // 2.5)))
