"""Installs and jobs ignore an activated conda env / virtualenv and compiler overrides from the shell.

2.2.0 smoke test: with a conda env active, compiling llama.cpp for the GPU failed in CMake's CUDA check with
"'_Float32' does not name a type" (system glibc headers through another toolchain).
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
from pathlib import Path

import pytest

from openlift_worker import system
from openlift_worker.envs import EnvManager, InstallError, Reporter
from openlift_worker.manifest import Step
from openlift_worker.settings import SettingsStore

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="POSIX paths and shell scripts")

CONDA = "/home/u/miniconda3"
ENV = f"{CONDA}/envs/ml"


def conda_shell(**extra) -> dict:
    return {
        "HOME": "/home/u", "LANG": "en_IN.UTF-8", "DISPLAY": ":0",
        "PATH": f"{ENV}/bin:{CONDA}/condabin:/usr/local/cuda-12.6/bin:/usr/local/bin:/usr/bin:/bin",
        "CONDA_PREFIX": ENV, "CONDA_DEFAULT_ENV": "ml", "CONDA_EXE": f"{CONDA}/bin/conda",
        "CONDA_PYTHON_EXE": f"{CONDA}/bin/python", "CONDA_SHLVL": "2", "CONDA_PREFIX_1": CONDA, "_CE_CONDA": "",
        "CC": f"{ENV}/bin/x86_64-conda-linux-gnu-cc", "CXX": f"{ENV}/bin/x86_64-conda-linux-gnu-c++",
        "CFLAGS": f"-march=nocona -isystem {ENV}/include", "CXXFLAGS": f"-std=c++17 -isystem {ENV}/include",
        "CPPFLAGS": f"-isystem {ENV}/include", "LDFLAGS": f"-Wl,-rpath,{ENV}/lib",
        "NVCC_PREPEND_FLAGS": f"-ccbin={ENV}/bin/x86_64-conda-linux-gnu-c++", "CUDA_HOME": ENV,
        "CMAKE_ARGS": f"-DCMAKE_FIND_ROOT_PATH={ENV}", "CMAKE_PREFIX_PATH": ENV,
        "LD_LIBRARY_PATH": f"{ENV}/lib:/usr/local/cuda-12.6/lib64", "PKG_CONFIG_PATH": f"{ENV}/lib/pkgconfig",
        **extra,
    }


@linux
def test_clean_env_leaves_out_conda_and_toolchain_overrides():
    env, removed = system.clean_env(conda_shell())
    assert env["PATH"] == "/usr/local/cuda-12.6/bin:/usr/local/bin:/usr/bin:/bin"
    assert env["LD_LIBRARY_PATH"] == "/usr/local/cuda-12.6/lib64"
    for k in ("CC", "CXX", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "NVCC_PREPEND_FLAGS", "CMAKE_ARGS",
              "CMAKE_PREFIX_PATH", "CONDA_PREFIX", "CONDA_EXE", "CONDA_PREFIX_1", "_CE_CONDA", "PKG_CONFIG_PATH"):
        assert k not in env, k
    assert "CUDA_HOME" not in env                      # it pointed into the conda env
    assert env["HOME"] == "/home/u" and env["LANG"] == "en_IN.UTF-8" and env["DISPLAY"] == ":0"
    assert f"PATH: {ENV}/bin" in removed and f"PATH: {CONDA}/condabin" in removed
    note = system.describe_removed(removed)
    assert note.startswith("Ignoring the active conda/virtual environment") and "NVCC_PREPEND_FLAGS" in note


@linux
def test_clean_env_keeps_a_system_toolkit_and_system_folders():
    shell = conda_shell(CUDA_HOME="/usr/local/cuda-12.6", CONDA_EXE="/usr/bin/conda")  # distro-packaged conda
    shell.pop("CONDA_PYTHON_EXE")
    env, _ = system.clean_env(shell)
    assert env["CUDA_HOME"] == "/usr/local/cuda-12.6"
    assert env["PATH"].endswith("/usr/local/bin:/usr/bin:/bin")  # /usr is never treated as a conda root
    plain = {"PATH": "/usr/bin:/bin", "HOME": "/home/u", "CUDA_PATH": "/usr/local/cuda"}
    assert system.clean_env(plain) == (plain, [])
    assert system.describe_removed([]) == ""


def _script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def fake_nvcc(home: Path, release: str, needs_ccbin: str | None = None) -> Path:
    """An nvcc that reports ``release``; with ``needs_ccbin`` it only compiles with that host compiler."""
    check = ""
    if needs_ccbin:
        check = (f'case " $* " in *" -ccbin {needs_ccbin} "*) ;; *) '
                 "echo \"/usr/include/stdlib.h:141:8: error: '_Float32' does not name a type\" >&2; exit 1;; esac\n")
    return _script(home / "bin" / "nvcc", f"""if [ "$1" = "--version" ]; then
  echo "Cuda compilation tools, release {release}, V{release}.1"; exit 0
fi
{check}out=""; prev=""
for a in "$@"; do [ "$prev" = "-o" ] && out="$a"; prev="$a"; done
[ -n "$out" ] && : > "$out"
exit 0
""")


@linux
def test_toolkit_discovery_skips_the_conda_envs_nvcc(tmp_path, monkeypatch):
    conda_env, sys_cuda = tmp_path / "miniconda3" / "envs" / "ml", tmp_path / "cuda-12.6"
    fake_nvcc(conda_env, "12.8")
    fake_nvcc(sys_cuda, "12.6")
    monkeypatch.setenv("CONDA_PREFIX", str(conda_env))
    monkeypatch.setenv("CONDA_EXE", str(tmp_path / "miniconda3" / "bin" / "conda"))
    monkeypatch.setenv("CUDA_HOME", str(conda_env))
    monkeypatch.setenv("PATH", f"{conda_env / 'bin'}{os.pathsep}{sys_cuda / 'bin'}{os.pathsep}/usr/bin:/bin")
    homes = [f["cuda_home"] for f in system.list_system_cudas()]
    assert str(sys_cuda) in homes and str(conda_env) not in homes
    assert system.find_system_cuda("", "12.4")["cuda_home"] == str(sys_cuda)
    # chosen explicitly in Settings → CUDA toolkit: honoured even inside a conda env
    assert system.find_system_cuda(str(conda_env), "12.4")["cuda_home"] == str(conda_env)


@pytest.fixture()
def envs(paths):
    store = SettingsStore(paths)
    store.update({"torch_variant": "cuda"})
    return EnvManager(paths, store, uv=shutil.which("uv"))


@linux
def test_nvcc_check_falls_back_to_a_supported_host_compiler(envs, tmp_path, monkeypatch):
    home = tmp_path / "cuda-12.6"
    nvcc = fake_nvcc(home, "12.6", needs_ccbin="/usr/bin/g++-12")
    monkeypatch.setattr(system, "host_cxx_compilers", lambda: ["/usr/bin/g++-14", "/usr/bin/g++-12"])
    lines: list[str] = []
    cxx = envs._check_nvcc({"cuda_home": str(home), "nvcc": str(nvcc), "version": "12.6"}, "llama.cpp",
                           Reporter(log=lines.append))
    assert cxx == "/usr/bin/g++-12"
    assert any("compiles with /usr/bin/g++-12" in ln for ln in lines)
    assert not any(envs.paths.cache.glob("nvcc-check-*"))          # the scratch folder is removed


@linux
def test_nvcc_check_uses_the_default_compiler_when_it_works(envs, tmp_path, monkeypatch):
    home = tmp_path / "cuda-12.6"
    nvcc = fake_nvcc(home, "12.6")
    monkeypatch.setattr(system, "host_cxx_compilers", lambda: ["/usr/bin/g++-12"])
    assert envs._check_nvcc({"cuda_home": str(home), "nvcc": str(nvcc), "version": "12.6"}, "x", Reporter()) is None


@linux
def test_nvcc_check_explains_a_toolkit_that_cannot_compile(envs, tmp_path, monkeypatch):
    home = tmp_path / "cuda-12.4"
    nvcc = fake_nvcc(home, "12.4", needs_ccbin="/nowhere/g++")
    monkeypatch.setattr(system, "host_cxx_compilers", lambda: [])
    with pytest.raises(InstallError) as e:
        envs._check_nvcc({"cuda_home": str(home), "nvcc": str(nvcc), "version": "12.4"}, "llama.cpp", Reporter())
    msg = str(e.value)
    assert "CUDA 12.4 compiler" in msg and "_Float32" in msg and "llama.cpp" in msg and "cuda-toolkit-12-6" in msg


@linux
def test_cuda_builds_get_this_toolkit_and_none_of_the_shells_settings(envs, tmp_path, monkeypatch):
    for k, v in conda_shell().items():
        if k not in ("HOME", "PATH"):
            monkeypatch.setenv(k, v)
    monkeypatch.setenv("PATH", f"{ENV}/bin:/usr/bin:/bin")
    st = Step.model_validate({"type": "pip", "packages": ["x"], "env": {"CMAKE_ARGS": "-DGGML_CUDA=on"}})
    ctx = {"src": tmp_path, "py": tmp_path / "env" / "bin" / "python", "cuda_home": "/usr/local/cuda-12.6",
           "cuda_host_cxx": "/usr/bin/g++-13", "manifest": None}
    env = envs._step_env(st, ctx)
    assert env["CUDACXX"] == "/usr/local/cuda-12.6/bin/nvcc" and env["CUDAToolkit_ROOT"] == "/usr/local/cuda-12.6"
    assert env["CUDA_HOME"] == "/usr/local/cuda-12.6" and env["CUDAHOSTCXX"] == "/usr/bin/g++-13"
    assert env["NVCC_CCBIN"] == "/usr/bin/g++-13" and env["CMAKE_ARGS"] == "-DGGML_CUDA=on"
    assert env["PATH"].split(os.pathsep)[:2] == ["/usr/local/cuda-12.6/bin", str(tmp_path / "env" / "bin")]
    assert f"{ENV}/bin" not in env["PATH"].split(os.pathsep)
    for k in ("CC", "CXX", "CFLAGS", "CXXFLAGS", "NVCC_PREPEND_FLAGS", "CONDA_PREFIX"):
        assert k not in env, k
    run = envs.runtime_env(next(iter(__import__("openlift_worker.manifest", fromlist=["x"]).load_manifests().values())))
    assert "CONDA_PREFIX" not in run and "CC" not in run and f"{ENV}/bin" not in run["PATH"].split(os.pathsep)
