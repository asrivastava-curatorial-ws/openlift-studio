"""Creates and maintains one isolated Python environment per backend, using uv.

Upstream code is never edited: git sources are checked out at pinned commits
and installed as-is; compiler quirks are handled with build flags only.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .manifest import BackendManifest, Step, step_applies
from .paths import AppPaths
from .procs import Cancelled, ProcessFailed, error_lines, run_streaming
from .settings import SettingsStore
from . import system

STAMP = ".openlift-stamp.json"


class InstallError(Exception):
    pass


@dataclass
class Reporter:
    """Receives install output. ``cancelled`` is polled between and during steps."""
    log: Callable[[str], None] = lambda line: None
    progress: Callable[[float, str], None] = lambda frac, msg: None
    cancelled: threading.Event = field(default_factory=threading.Event)


def find_uv() -> str | None:
    env = os.environ.get("OPENLIFT_UV")
    if env and Path(env).exists():
        return env
    exe = shutil.which("uv")
    if exe:
        return exe
    # Bundled next to the worker (Tauri sidecar layout) or in ~/.local/bin
    for cand in (Path(sys.executable).parent / ("uv.exe" if sys.platform == "win32" else "uv"),
                 Path.home() / ".local" / "bin" / "uv", Path.home() / ".cargo" / "bin" / "uv"):
        if cand.exists():
            return str(cand)
    return None


class EnvManager:
    def __init__(self, paths: AppPaths, store: SettingsStore, uv: str | None = None):
        self.paths = paths
        self.store = store
        self.uv = uv or find_uv()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ status
    def _stamp_path(self, m: BackendManifest) -> Path:
        return self.paths.env_dir(m.id) / STAMP

    def read_stamp(self, m: BackendManifest) -> dict | None:
        p = self._stamp_path(m)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text("utf-8"))
        except Exception:
            return None

    def _read_stamp_of(self, backend_id: str) -> dict | None:
        p = self.paths.env_dir(backend_id) / STAMP
        try:
            return json.loads(p.read_text("utf-8")) if p.exists() else None
        except (OSError, ValueError):
            return None

    def fingerprint(self, m: BackendManifest) -> str:
        s = self.store.settings
        return m.fingerprint({"torch_variant": s.torch_variant})

    def status(self, m: BackendManifest) -> dict:
        plat = system.platform_key()
        if m.external:
            path = self.store.settings.lichtfeld_path
            ok = bool(path) and Path(path).exists()
            return {"state": "ready" if ok else "not_configured", "external": True, "path": path or None}
        if plat not in m.platforms:
            return {"state": "unsupported", "reason": f"{m.title} is not available on {plat}"}
        stamp = self.read_stamp(m)
        if not stamp:
            partial = self.paths.env_dir(m.id).exists()
            return {"state": "partial" if partial else "not_installed"}
        state = "installed" if stamp.get("fingerprint") == self.fingerprint(m) else "outdated"
        if m.base and state == "installed":
            base = self._read_stamp_of(m.base)
            if not base or base.get("installed_at") != stamp.get("base_installed_at"):
                state = "outdated"  # the engine it builds on was removed or installed again
        return {"state": state, "installed_at": stamp.get("installed_at"), "versions": stamp.get("versions", {}),
                "cuda_home": stamp.get("cuda_home")}

    def missing_top_up(self, m: BackendManifest) -> list[str]:
        """Packages in the manifest's ``top_up`` that this installed environment does not have yet."""
        stamp = self.read_stamp(m)
        if not stamp or not m.top_up:
            return []
        have = set(stamp.get("top_up") or [])
        return [r for r in m.top_up if r not in have]

    def top_up(self, m: BackendManifest, rep: Reporter) -> list[str]:
        """Add the missing ``top_up`` packages to an installed environment (seconds; no rebuild)."""
        missing = self.missing_top_up(m)
        if not missing:
            return []
        if not self._lock.acquire(timeout=900):
            raise InstallError("Another environment install is running; try again when it has finished.")
        try:
            env_dir = self.paths.env_dir(m.id)
            constraints = env_dir / "openlift-constraints.txt"
            if not constraints.exists():
                constraints.write_text("", "utf-8")
            ctx = {"py": self.paths.env_python(m.id), "constraints": constraints, "torch_cuda": None}
            self._run(self._pip_cmd(ctx, use_torch_index=False) + missing, rep)
            stamp = self.read_stamp(m) or {}
            stamp["top_up"] = sorted(set(stamp.get("top_up") or []) | set(missing))
            self._stamp_path(m).write_text(json.dumps(stamp, indent=2), "utf-8")
            return missing
        finally:
            self._lock.release()

    def is_ready(self, m: BackendManifest) -> bool:
        return self.status(m)["state"] in ("installed", "ready")

    # ----------------------------------------------------------------- helpers
    def _base_env(self) -> dict[str, str]:
        env, _ = system.clean_env()  # no conda/venv activation or compiler overrides from the shell
        env.update({
            "UV_CACHE_DIR": str(self.paths.cache / "uv"),
            "UV_PYTHON_INSTALL_DIR": str(self.paths.python),
            # keep compiler / JIT caches off the system disk too (default: ~/.cache, ~/.triton)
            "XDG_CACHE_HOME": str(self.paths.cache / "xdg"),
            "TORCH_EXTENSIONS_DIR": str(self.paths.cache / "torch_extensions"),
            "TRITON_CACHE_DIR": str(self.paths.cache / "triton"),
            "UV_HTTP_TIMEOUT": "900",
            "UV_NO_PROGRESS": "1",
            "PYTHONUTF8": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        })
        return env

    def _run(self, cmd: list[str], rep: Reporter, *, cwd: Path | None = None, env: dict | None = None,
             timeout: float | None = None) -> None:
        tail: deque[str] = deque(maxlen=40)
        errors: list[str] = []

        def on_line(line: str, cr: bool) -> None:
            if not cr:
                tail.append(line)
                if len(errors) < 8:
                    errors.extend(e for e in error_lines([line]) if e not in errors)
            rep.log(line)

        rep.log("$ " + " ".join(str(c) for c in cmd))
        code = run_streaming(cmd, on_line=on_line, cwd=cwd, env=env or self._base_env(),
                             cancel_event=rep.cancelled, timeout=timeout)
        if code != 0:
            raise ProcessFailed(cmd, code, list(tail), errors)

    def pypi_index(self) -> str | None:
        return self.store.settings.pypi_index_url or None

    def torch_index(self, cuda: str) -> str | None:
        s = self.store.settings
        if s.torch_variant == "cuda":
            return f"{s.torch_index_base}/{cuda}"
        if s.torch_variant == "cpu":
            return f"{s.torch_index_base}/cpu"
        return None  # plain PyPI

    def _gpu_cc(self) -> float | None:
        gpus = system.detect_gpus()
        idx = self.store.settings.gpu_index
        for g in gpus:
            if g.index == idx:
                return g.compute_capability
        return gpus[0].compute_capability if gpus else None

    def _cuda_arch_list(self) -> str:
        cc = self._gpu_cc()
        if cc:
            return f"{cc:.1f}"
        return "7.5;8.0;8.6;8.9;9.0+PTX"

    # ----------------------------------------------------------------- install
    def install(self, m: BackendManifest, rep: Reporter) -> dict:
        if m.external:
            raise InstallError(f"{m.title} is an external program; set its path in Settings.")
        plat = system.platform_key()
        if plat not in m.platforms:
            raise InstallError(f"{m.title} is not supported on {plat}.")
        if not self.uv:
            raise InstallError("uv was not found. It is bundled with the desktop app; for a source checkout install it from https://docs.astral.sh/uv/.")
        if not self.paths.storage_available():
            raise InstallError(f"The storage folder {self.paths.storage} is not available. Connect its drive, "
                               "or choose another folder in Settings → Storage.")
        if not self._lock.acquire(blocking=False):
            raise InstallError("Another environment install is already running.")
        try:
            return self._install(m, rep, plat)
        finally:
            self._lock.release()

    def _install(self, m: BackendManifest, rep: Reporter, plat: str) -> dict:
        s = self.store.settings
        env_dir = self.paths.env_dir(m.id)
        src = self.paths.backend_src(m.id)
        gpu_cc = self._gpu_cc()
        steps = [st for st in m.steps if step_applies(st, platform=plat, torch_variant=s.torch_variant, gpu_cc=gpu_cc)]
        total = len(steps) + 2
        started = time.time()
        rep.progress(0.0, f"Creating Python {m.python} environment")
        note = system.describe_removed(system.clean_env()[1])
        if note:
            rep.log(note)
        if env_dir.exists():
            shutil.rmtree(env_dir, ignore_errors=True)
        src.mkdir(parents=True, exist_ok=True)
        self._run([self.uv, "venv", "--python", m.python, "--python-preference", "only-managed",
                   "--no-project", str(env_dir)], rep)
        py = self.paths.env_python(m.id)
        ctx: dict = {"cuda_home": None, "torch_cuda": None, "constraints": env_dir / "openlift-constraints.txt",
                     "py": py, "src": src, "manifest": m}
        ctx["constraints"].write_text("", "utf-8")
        base_stamp = None
        if m.base:
            base_stamp = self._read_stamp_of(m.base)
            if not base_stamp:
                raise InstallError(f"{m.title} builds on another engine ({m.base}) that is not installed yet. Install that first.")
            self._layer_on(m, rep)
        for i, st in enumerate(steps, start=1):
            if rep.cancelled.is_set():
                raise Cancelled()
            title = st.title or st.type
            rep.progress(i / total, title)
            rep.log(f"==> [{i}/{len(steps)}] {title}")
            handler = getattr(self, f"_step_{st.type}")
            try:
                handler(st, ctx, rep)
            except (InstallError, ProcessFailed) as e:
                if not st.optional:
                    raise
                rep.log(f"(optional) {title} did not work here, going on without it: {str(e).splitlines()[0][:300]}")
        if m.top_up:
            rep.log("==> Extra packages: " + ", ".join(m.top_up))
            self._run(self._pip_cmd(ctx) + list(m.top_up), rep)
        rep.progress((total - 1) / total, "Verifying")
        versions = self._verify(m, ctx, rep)
        stamp = {
            "backend": m.id, "fingerprint": self.fingerprint(m), "installed_at": time.time(),
            "duration_s": round(time.time() - started, 1), "python": m.python, "platform": plat,
            "torch_variant": s.torch_variant, "cuda_home": ctx["cuda_home"], "gpu_cc": gpu_cc,
            "steps": [st.title or st.type for st in steps], "versions": versions, "top_up": list(m.top_up),
        }
        if base_stamp:
            stamp["base_installed_at"] = base_stamp.get("installed_at")
        (env_dir / STAMP).write_text(json.dumps(stamp, indent=2), "utf-8")
        rep.progress(1.0, "Installed")
        return stamp

    def _site_packages(self, backend_id: str) -> Path:
        env = self.paths.env_dir(backend_id)
        found = [env / "Lib" / "site-packages"] if sys.platform == "win32" else sorted(env.glob("lib/python3*/site-packages"))
        if not found or not found[0].is_dir():
            raise InstallError(f"The environment of {backend_id} is incomplete; install it again.")
        return found[0]

    def _layer_on(self, m: BackendManifest, rep: Reporter) -> None:
        """Let this environment see the packages of ``m.base``: its own packages come first on sys.path,
        the base's after them. The path is relative to sys.prefix, so moving the storage folder keeps it."""
        own, base = self._site_packages(m.id), self._site_packages(m.base)
        if own.parent.name != base.parent.name:
            raise InstallError(f"{m.title} needs the same Python version as {m.base}; install {m.base} again.")
        rel = os.path.relpath(base, self.paths.env_dir(m.id))
        (own / "zz_openlift_base.pth").write_text(
            f"import os, sys, site; site.addsitedir(os.path.normpath(os.path.join(sys.prefix, {rel!r})))\n", "utf-8")
        rep.log(f"Using the packages of {m.base} (nothing is installed twice)")

    def _verify(self, m: BackendManifest, ctx: dict, rep: Reporter) -> dict:
        versions: dict = {}
        if m.verify:
            out: list[str] = []
            env = self.runtime_env(m, cuda_home=ctx["cuda_home"])
            code = run_streaming([str(ctx["py"]), "-c", m.verify], on_line=lambda l, cr: (out.append(l), rep.log(l)),
                                 env=env, cancel_event=rep.cancelled, timeout=600)
            if code != 0:
                raise InstallError("Verification failed:\n" + "\n".join(out[-20:]))
            versions["verify"] = out[-3:]
        return versions

    def _pip_cmd(self, ctx: dict, *, index_url: str | None = None, extra: list[str] | None = None,
                 no_deps: bool = False, no_build_isolation: bool = False, use_torch_index: bool = True) -> list[str]:
        cmd = [self.uv, "pip", "install", "--python", str(ctx["py"])]
        base = index_url or self.pypi_index()
        if base:
            cmd += ["--index-url", base]
        extras = list(extra or [])
        if use_torch_index and ctx.get("torch_cuda"):
            t = self.torch_index(ctx["torch_cuda"])
            if t:
                extras.append(t)
        for e in extras:
            cmd += ["--extra-index-url", e]
        if extras:
            cmd += ["--index-strategy", "unsafe-best-match"]
        if no_deps:
            cmd.append("--no-deps")
        if no_build_isolation:
            cmd.append("--no-build-isolation")
        cmd += ["-c", str(ctx["constraints"])]
        return cmd

    def _expand(self, value: str, ctx: dict) -> str:
        value = value.replace("{src}", str(ctx["src"]))
        if "{cuda_arch}" in value:  # CMake form of this GPU's architecture, e.g. 8.6 -> 86
            cc = self._gpu_cc()
            value = value.replace("{cuda_arch}", str(int(round(cc * 10))) if cc else "native")
        if "{cuda_arch_dotted}" in value:  # natten's form, e.g. 8.6
            cc = self._gpu_cc()
            value = value.replace("{cuda_arch_dotted}", f"{cc:.1f}" if cc else "8.0;8.6;8.9;9.0")
        if "{build_jobs}" in value:
            value = value.replace("{build_jobs}", str(system.auto_build_jobs(self.store.settings.max_build_jobs)))
        return value

    # ------------------------------------------------------------- step types
    def _step_torch(self, st: Step, ctx: dict, rep: Reporter) -> None:
        s = self.store.settings
        plat = system.platform_key()
        local = ""
        if s.torch_variant == "cuda":
            local = f"+{st.cuda}"
        elif s.torch_variant == "cpu" and plat != "macos":
            local = "+cpu"
        pins = []
        for name, ver in (("torch", st.torch), ("torchvision", st.torchvision), ("torchaudio", st.torchaudio)):
            if ver:
                pins.append(f"{name}=={ver}{local}")
        index = self.torch_index(st.cuda)
        cmd = [self.uv, "pip", "install", "--python", str(ctx["py"])]
        if index:
            cmd += ["--index-url", index]
        elif self.pypi_index():
            cmd += ["--index-url", self.pypi_index()]
        cmd += pins
        self._run(cmd, rep, env=self._step_env(st, ctx), timeout=st.timeout_s or 7200)
        ctx["torch_cuda"] = st.cuda if s.torch_variant != "pypi" else None
        with open(ctx["constraints"], "a", encoding="utf-8") as f:
            for p in pins:
                f.write(p + "\n")

    def _step_pip(self, st: Step, ctx: dict, rep: Reporter) -> None:
        extra: list[str] = []
        index_url = None
        if st.index_url == "@torch":
            t = self.torch_index(st.cuda)
            if t:
                extra.append(t)
        elif st.index_url:
            extra.append(st.index_url)
        cmd = self._pip_cmd(ctx, index_url=index_url, extra=extra, no_deps=st.no_deps,
                            no_build_isolation=st.no_build_isolation)
        if st.find_links:
            cmd += ["--find-links", st.find_links]
        cmd += [self._expand(p, ctx) for p in st.packages] + list(st.extra_args)
        self._run(cmd, rep, env=self._step_env(st, ctx), timeout=st.timeout_s or 7200)

    def _git(self, args: list[str], rep: Reporter, cwd: Path | None = None, extra_config: dict | None = None) -> None:
        cmd = ["git"]
        for k, v in (extra_config or {}).items():
            cmd += ["-c", f"{k}={v}"]
        self._run(cmd + args, rep, cwd=cwd, timeout=3600)

    def _step_git(self, st: Step, ctx: dict, rep: Reporter) -> None:
        if not shutil.which("git"):
            raise InstallError("git is required to fetch pinned upstream sources. Install git and retry.")
        dest = ctx["src"] / (st.dest or Path(st.url).stem)
        if dest.exists():
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=dest, capture_output=True, text=True)
            if head.returncode == 0 and head.stdout.strip() == st.rev:
                rep.log(f"{dest.name} already at {st.rev[:10]}")
                self._submodules(st, dest, rep)
                return
            shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        self._git(["init", "-q"], rep, cwd=dest)
        self._git(["remote", "add", "origin", st.url], rep, cwd=dest)
        try:
            self._git(["fetch", "-q", "--depth", "1", "origin", st.rev], rep, cwd=dest)
        except ProcessFailed:
            rep.log("shallow fetch by commit failed; fetching full history")
            self._git(["fetch", "-q", "origin"], rep, cwd=dest)
        self._git(["-c", "advice.detachedHead=false", "checkout", "-q", "--detach", st.rev if st.rev else "FETCH_HEAD"], rep, cwd=dest)
        self._submodules(st, dest, rep)

    def _submodules(self, st: Step, dest: Path, rep: Reporter) -> None:
        if not st.submodules:
            return
        try:
            self._git(["submodule", "update", "--init", "--recursive"], rep, cwd=dest)
        except ProcessFailed:
            if not st.mirrors:
                raise
            rep.log("submodule fetch failed; retrying through mirrors")
            cfg = {f"url.{mirror}.insteadOf": orig for orig, mirror in st.mirrors.items()}
            self._git(["submodule", "sync", "--recursive"], rep, cwd=dest)
            self._git(["submodule", "update", "--init", "--recursive"], rep, cwd=dest, extra_config=cfg)

    def _step_pip_local(self, st: Step, ctx: dict, rep: Reporter) -> None:
        path = ctx["src"] / st.path
        if not path.exists():
            raise InstallError(f"missing source folder {path}")
        if st.needs_cuda_toolkit and not ctx.get("cuda_home"):
            raise InstallError("This step needs a CUDA toolkit but none was configured (cuda_toolkit step missing).")
        cmd = self._pip_cmd(ctx, no_build_isolation=st.no_build_isolation)
        # Always compile from the pinned source: never reuse a wheel cached from a build
        # against another torch/CUDA combination.
        cmd += ["--no-cache", str(path)]
        self._run(cmd, rep, cwd=path, env=self._step_env(st, ctx), timeout=st.timeout_s or 7200)

    def _step_cuda_toolkit(self, st: Step, ctx: dict, rep: Reporter) -> None:
        want = st.version or "12.0"
        s = self.store.settings
        found = system.list_system_cudas(s.cuda_home)
        too_old = [f for f in found if not system.cuda_meets(f["version"], want)]
        for f in too_old:
            rep.log(f"Skipping CUDA {f['version']} at {f['cuda_home']}: this tool needs CUDA {want} or a newer "
                    f"{want.split('.')[0]}.x")
        best = system.find_system_cuda(s.cuda_home, min_version=want)
        if best:
            rep.log(f"Using CUDA toolkit {best['version']} at {best['cuda_home']}")
            ctx["cuda_home"] = best["cuda_home"]
            if system.platform_key() == "linux":
                ctx["cuda_host_cxx"] = self._check_nvcc(best, ctx["manifest"].title, rep)
            return
        raise InstallError(cuda_toolkit_help(ctx["manifest"].title, want, too_old))

    def _check_nvcc(self, cuda: dict, title: str, rep: Reporter) -> str | None:
        """Compile a few lines of CUDA with this toolkit before a long build (seconds), so a toolkit and C++
        compiler that do not work together fail clearly here instead of deep inside CMake. Returns the host
        C++ compiler to use when nvcc's default one does not work with it (None: the default works)."""
        self.paths.cache.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="nvcc-check-", dir=str(self.paths.cache)))
        try:
            src = work / "check.cu"
            src.write_text(NVCC_CHECK, "utf-8")
            env = self._base_env()
            env["PATH"] = str(Path(cuda["cuda_home"]) / "bin") + os.pathsep + env.get("PATH", "")
            first = ""
            for cxx in [None, *system.host_cxx_compilers()]:
                cmd = [cuda["nvcc"], "-c", str(src), "-o", str(work / "check.o")] + (["-ccbin", cxx] if cxx else [])
                try:
                    r = subprocess.run(cmd, env=env, cwd=str(work), capture_output=True, text=True, timeout=300)
                    out, code = (r.stdout or "") + (r.stderr or ""), r.returncode
                except (OSError, subprocess.TimeoutExpired) as e:
                    out, code = str(e), -1
                if code == 0:
                    rep.log(f"CUDA {cuda['version']} check: compiles with "
                            + (f"{cxx} (the default C++ compiler does not work with this nvcc)" if cxx
                               else "the system C++ compiler"))
                    return cxx
                first = first or out
            lines = [ln.strip() for ln in first.splitlines() if ln.strip()]
            errs = [ln for ln in lines if "error" in ln.lower()][:6] or lines[-6:]
            raise InstallError(
                f"The CUDA {cuda['version']} compiler at {cuda['cuda_home']} cannot compile a small test file with "
                f"this PC's C++ compiler, so {title} cannot be built for the GPU:\n  " + "\n  ".join(errs) +
                "\nInstall a newer CUDA 12 toolkit (Ubuntu 24.04: sudo apt install cuda-toolkit-12-6 from NVIDIA's "
                "repository) or the C++ compiler it supports (sudo apt install g++-13), then retry. "
                "Settings → CUDA toolkit chooses between several toolkits.")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _step_python(self, st: Step, ctx: dict, rep: Reporter) -> None:
        env = self._step_env(st, ctx)
        cwd = ctx["src"] / st.cwd if st.cwd else None
        self._run([str(ctx["py"]), "-c", st.code or ""] + st.args, rep, cwd=cwd, env=env, timeout=st.timeout_s or 3600)

    def _step_run(self, st: Step, ctx: dict, rep: Reporter) -> None:
        env = self._step_env(st, ctx)
        cwd = ctx["src"] / st.cwd if st.cwd else ctx["src"]
        args = [self._expand(a, ctx) for a in st.args]
        self._run(args, rep, cwd=cwd, env=env, timeout=st.timeout_s or 3600)

    def _step_env(self, st: Step, ctx: dict) -> dict[str, str]:
        env = self._base_env()
        env["OPENLIFT_SRC"] = str(ctx["src"])
        env["VIRTUAL_ENV"] = str(Path(ctx["py"]).parent.parent)
        env["PATH"] = str(Path(ctx["py"]).parent) + os.pathsep + env.get("PATH", "")
        if ctx.get("cuda_home"):
            env["CUDA_HOME"] = ctx["cuda_home"]
            env["CUDA_PATH"] = ctx["cuda_home"]
            env["PATH"] = str(Path(ctx["cuda_home"]) / "bin") + os.pathsep + env["PATH"]
            # CMake's enable_language(CUDA) and FindCUDAToolkit: exactly this toolkit, never another nvcc
            env["CUDACXX"] = str(Path(ctx["cuda_home"]) / "bin" / ("nvcc.exe" if sys.platform == "win32" else "nvcc"))
            env["CUDAToolkit_ROOT"] = ctx["cuda_home"]
            if ctx.get("cuda_host_cxx"):  # the C++ compiler the nvcc check found to work with this toolkit
                env["CUDAHOSTCXX"] = ctx["cuda_host_cxx"]
                env["NVCC_CCBIN"] = ctx["cuda_host_cxx"]
            env.setdefault("TORCH_CUDA_ARCH_LIST", self._cuda_arch_list())
            env["MAX_JOBS"] = str(system.auto_build_jobs(self.store.settings.max_build_jobs))
            env.setdefault("FORCE_CUDA", "1")
        env.update({k: self._expand(v, ctx) for k, v in st.env.items()})
        return env

    # --------------------------------------------------------------- runtime
    def runtime_env(self, m: BackendManifest, cuda_home: str | None = None, offline: bool = True) -> dict[str, str]:
        """Environment for adapters running inside backend ``m``."""
        env = self._base_env()
        stamp = self.read_stamp(m) or {}
        cuda_home = cuda_home or stamp.get("cuda_home")
        py = self.paths.env_python(m.id)
        env.update({
            "OPENLIFT_SRC": str(self.paths.backend_src(m.id)),
            "OPENLIFT_BACKEND": m.id,
            **({"OPENLIFT_BASE_SRC": str(self.paths.backend_src(m.base))} if m.base else {}),
            "VIRTUAL_ENV": str(self.paths.env_dir(m.id)),
            "OPENLIFT_MODELS": str(self.paths.models),
            "HF_HOME": str(self.paths.hf_home),
            "HF_HUB_CACHE": str(self.paths.hf_hub_cache),
            "NUNIF_HOME": str(self.paths.nunif_home),
            "TORCH_HOME": str(self.paths.torch_home),
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(self.store.settings.gpu_index),
            "TOKENIZERS_PARALLELISM": "false",
        })
        env["PATH"] = str(py.parent) + os.pathsep + env.get("PATH", "")
        if offline:
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
        if cuda_home:
            env["CUDA_HOME"] = cuda_home
            env["PATH"] = str(Path(cuda_home) / "bin") + os.pathsep + env["PATH"]
        if self.store.settings.hf_endpoint:
            env["HF_ENDPOINT"] = self.store.settings.hf_endpoint
        return env

    def uninstall(self, m: BackendManifest) -> None:
        for d in (self.paths.env_dir(m.id), self.paths.backend_src(m.id)):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)


# Compiled by _check_nvcc: glibc's stdlib.h/math.h through nvcc, the part of a CUDA build that fails when the
# toolkit and the C++ compiler do not match (e.g. "'_Float32' does not name a type").
NVCC_CHECK = """#include <cmath>
#include <cstdio>
#include <cstdlib>
__global__ void scale(float* x, float k) { x[threadIdx.x] = sqrtf(x[threadIdx.x]) * k; }
int main() { std::printf("%d\\n", std::abs(-1)); return 0; }
"""


def cuda_toolkit_help(title: str, want: str, too_old: list[dict]) -> str:
    """How to get a CUDA toolkit that can compile ``title``; names any toolkit found that is too old."""
    major = want.split(".")[0]
    lines = [f"{title} compiles GPU code at install time and needs the CUDA {want} toolkit or a newer {major}.x (nvcc)."]
    for f in too_old:
        lines.append(f"Found CUDA {f['version']} at {f['cuda_home']}, which is too old for it.")
    if system.platform_key() == "windows":
        lines += [f"Install CUDA {major}.6 from https://developer.nvidia.com/cuda-{major}-6-0-download-archive "
                  "(with Visual Studio 2022 Build Tools), then retry."]
    else:
        lines += [
            "Ubuntu/Kubuntu 24.04, from NVIDIA's repository (installs beside any older toolkit, drivers untouched):",
            "  wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb",
            f"  sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt update && sudo apt install -y cuda-toolkit-{major}-6",
            f"Then retry: OpenLift finds /usr/local/cuda-{major}.6 by itself (or set Settings → CUDA toolkit).",
        ]
    return "\n".join(lines)
