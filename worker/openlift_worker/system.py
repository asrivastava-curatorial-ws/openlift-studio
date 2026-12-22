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


# Shell settings that point compilers, CUDA or Python at another installation: an activated conda/mamba
# environment or virtualenv, or a toolchain override. OpenLift's installs and jobs use the system compilers,
# a system CUDA toolkit and their own uv-managed Python, so these are left out of every child process.
# (An active conda env gave the 2.2.0 smoke test "'_Float32' does not name a type" while compiling llama.cpp.)
SHELL_OVERRIDES = frozenset({
    "VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONUSERBASE", "_PYTHON_SYSCONFIGDATA_NAME",
    "CC", "CXX", "CPP", "CXXCPP", "FC", "F77", "F90", "F95", "AR", "AS", "LD", "NM", "RANLIB", "STRIP", "OBJCOPY",
    "OBJDUMP", "READELF", "SIZE", "STRINGS", "ADDR2LINE", "CXXFILT", "ELFEDIT", "GPROF", "GCC", "GXX", "GCC_AR",
    "GCC_NM", "GCC_RANLIB", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "FFLAGS", "FORTRANFLAGS", "DEBUG_CFLAGS",
    "DEBUG_CXXFLAGS", "DEBUG_CPPFLAGS", "DEBUG_FFLAGS", "DEBUG_FORTRANFLAGS", "LDSHARED", "CPATH",
    "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH", "LIBRARY_PATH", "CMAKE_ARGS", "CMAKE_PREFIX_PATH",
    "CMAKE_GENERATOR", "MESON_ARGS", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "NVCC_CCBIN", "CUDAHOSTCXX",
    "CUDACXX", "CUDAToolkit_ROOT", "CUDA_TOOLKIT_ROOT_DIR", "CUDA_ROOT", "CUDA_BIN_PATH", "HOST", "BUILD",
    "build_alias", "host_alias", "CONDA_BUILD_SYSROOT",
})
SHELL_OVERRIDE_PREFIXES = ("CONDA_", "_CONDA", "MAMBA_", "_CE_")
_PATH_LISTS = ("PATH", "LD_LIBRARY_PATH", "PKG_CONFIG_PATH", "CUDA_HOME", "CUDA_PATH")
_SYSTEM_ROOTS = {"/", "/usr", "/usr/local", "/opt", "/bin", "/sbin", "/home", "/root", "/snap"}


def foreign_roots(environ: dict | None = None) -> list[str]:
    """Folders of an activated conda/mamba environment (and its base install) or virtualenv."""
    environ = os.environ if environ is None else environ
    roots: list[str] = []
    for k, v in environ.items():
        if v and (k in ("CONDA_PREFIX", "CONDA_ROOT", "MAMBA_ROOT_PREFIX", "VIRTUAL_ENV") or
                  re.fullmatch(r"CONDA_PREFIX_\d+", k)):
            roots.append(v)
    for k in ("CONDA_EXE", "CONDA_PYTHON_EXE"):  # <base>/bin/conda, <base>/bin/python (Scripts\ on Windows)
        if environ.get(k):
            roots.append(str(Path(environ[k]).parent.parent))
    home = str(Path.home())
    out: list[str] = []
    for r in roots:
        try:
            r = os.path.normcase(os.path.abspath(r))
        except (OSError, ValueError):
            continue
        if r in _SYSTEM_ROOTS or r == os.path.normcase(home) or len(Path(r).parts) < 3 or r in out:
            continue
        out.append(r)
    return out


def _inside(path: str, roots: list[str]) -> bool:
    try:
        p = os.path.normcase(os.path.abspath(path))
    except (OSError, ValueError):
        return False
    return any(p == r or p.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def clean_env(environ: dict | None = None) -> tuple[dict[str, str], list[str]]:
    """A copy of the environment without conda/venv activation and toolchain overrides.

    Returns (env, removed): removed names the variables dropped and, as "PATH: <dir>", the path entries left out.
    """
    environ = dict(os.environ if environ is None else environ)
    roots = foreign_roots(environ)
    env: dict[str, str] = {}
    removed: list[str] = []
    for k, v in environ.items():
        if k in SHELL_OVERRIDES or k.startswith(SHELL_OVERRIDE_PREFIXES):
            removed.append(k)
            continue
        if k in _PATH_LISTS and roots:
            parts = [x for x in v.split(os.pathsep) if x]
            keep = [x for x in parts if not _inside(x, roots)]
            removed += [f"{k}: {x}" for x in parts if x not in keep]
            if not keep:
                continue
            v = os.pathsep.join(keep)
        env[k] = v
    return env, removed


def describe_removed(removed: list[str]) -> str:
    """One readable line for the install log about what clean_env() left out."""
    names = [r for r in removed if ":" not in r]
    dirs = [r.split(": ", 1)[1] for r in removed if r.startswith("PATH: ")]
    bits = []
    if any(n.startswith(SHELL_OVERRIDE_PREFIXES) for n in names) or dirs:
        bits.append("the active conda/virtual environment" + (f" ({', '.join(dirs[:3])}{', …' if len(dirs) > 3 else ''})"
                                                             if dirs else ""))
    tool = [n for n in names if not n.startswith(SHELL_OVERRIDE_PREFIXES)]
    if tool:
        bits.append("these shell settings: " + ", ".join(tool[:12]) + (", …" if len(tool) > 12 else ""))
    return "Ignoring " + " and ".join(bits) + ". OpenLift builds with the system compilers and toolkit." if bits else ""


def list_system_cudas(cuda_home_override: str = "") -> list[dict]:
    """Every CUDA toolkit found, in search order: [{'cuda_home', 'nvcc', 'version'}]."""
    candidates: list[Path] = []
    if cuda_home_override:  # set in Settings: used even inside a conda environment
        candidates.append(Path(cuda_home_override))
    env, _ = clean_env()    # an activated conda env's nvcc or CUDA_HOME is not a system toolkit
    for var in ("CUDA_HOME", "CUDA_PATH"):
        if env.get(var):
            candidates.append(Path(env[var]))
    which = shutil.which("nvcc", path=env.get("PATH", ""))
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


def host_cxx_compilers() -> list[str]:
    """Other versioned GNU C++ compilers on this PC (newest first), to try with nvcc when the default
    ``g++`` is newer than the CUDA toolkit supports. Linux only; empty elsewhere."""
    if not sys.platform.startswith("linux"):
        return []
    default = shutil.which("g++")
    seen = {os.path.realpath(default)} if default else set()
    found = []
    for f in Path("/usr/bin").glob("g++-[0-9]*"):
        m = re.fullmatch(r"g\+\+-(\d+)", f.name)
        real = os.path.realpath(f)
        if m and real not in seen:
            seen.add(real)
            found.append((int(m.group(1)), str(f)))
    return [f for _, f in sorted(found, reverse=True)]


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
