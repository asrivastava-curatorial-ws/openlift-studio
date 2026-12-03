from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

from openlift_worker.envs import EnvManager, InstallError, Reporter
from openlift_worker.manifest import BackendManifest, step_applies, load_manifests, Step, When
from openlift_worker.settings import SettingsStore

needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason="uv not installed")


def manifest(steps, python="3.12", verify=None, **kw):
    return BackendManifest.model_validate({"id": "tiny", "title": "Tiny", "summary": "", "python": python,
                                           "platforms": ["linux", "windows", "macos"], "steps": steps,
                                           "verify": verify, **kw})


@pytest.fixture()
def envs(paths):
    store = SettingsStore(paths)
    store.update({"torch_variant": "pypi"})
    return EnvManager(paths, store, uv=shutil.which("uv"))


@needs_uv
def test_real_install_status_and_fingerprint(envs, paths):
    m = manifest([{"type": "pip", "title": "six", "packages": ["six==1.17.0"]}],
                 verify="import six; print('six', six.__version__)")
    lines: list[str] = []
    stamp = envs.install(m, Reporter(log=lines.append))
    assert envs.status(m)["state"] == "installed"
    assert any("six 1.17.0" in l for l in stamp["versions"]["verify"])
    out = subprocess.run([str(paths.env_python("tiny")), "-c", "import six, sys; print(sys.version_info[:2])"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "(3, 12)"
    changed = manifest([{"type": "pip", "packages": ["six==1.16.0"]}])
    assert envs.status(changed)["state"] == "outdated"
    envs.uninstall(m)
    assert envs.status(m)["state"] == "not_installed"


@needs_uv
def test_git_step_checks_out_pinned_commit(envs, paths, tmp_path):
    repo = tmp_path / "upstream"
    repo.mkdir()
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(git + ["init", "-q"], cwd=repo, check=True)
    (repo / "f.txt").write_text("v1")
    subprocess.run(git + ["add", "."], cwd=repo, check=True)
    subprocess.run(git + ["commit", "-qm", "one"], cwd=repo, check=True)
    first = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    (repo / "f.txt").write_text("v2")
    subprocess.run(git + ["commit", "-qam", "two"], cwd=repo, check=True)
    subprocess.run(["git", "config", "uploadpack.allowAnySHA1InWant", "true"], cwd=repo, check=True)
    m = manifest([{"type": "git", "url": f"file://{repo}", "rev": first, "dest": "up"}])
    envs.install(m, Reporter())
    assert (paths.backend_src("tiny") / "up" / "f.txt").read_text() == "v1"


@needs_uv
def test_cuda_toolkit_step_explains_how_to_get_nvcc(envs, monkeypatch):
    """1.1.2 bug: Ubuntu's apt CUDA 12.0 (/usr/bin/nvcc) was accepted for a CUDA 12.4 build and
    CuMesh failed to compile. A too-old toolkit is now named and skipped, with install instructions."""
    from openlift_worker import system
    old = {"cuda_home": "/usr", "nvcc": "/usr/bin/nvcc", "version": "12.0"}
    monkeypatch.setattr(system, "list_system_cudas", lambda *_: [old])
    m = manifest([{"type": "cuda_toolkit", "version": "12.4", "pip_packages": ["nvidia-cuda-nvcc-cu12"]}])
    with pytest.raises(InstallError) as e:
        envs.install(m, Reporter())
    msg = str(e.value)
    assert "CUDA 12.0 at /usr" in msg and "too old" in msg and "cuda-toolkit-12-6" in msg


def test_cuda_toolkit_selection(monkeypatch):
    from openlift_worker import system
    tk = {"/usr": "12.0", "/usr/local/cuda-12.6": "12.6", "/usr/local/cuda-12.8": "12.8", "/usr/local/cuda-13.0": "13.0"}
    monkeypatch.setattr(system, "list_system_cudas",
                        lambda *_: [{"cuda_home": h, "nvcc": h + "/bin/nvcc", "version": v} for h, v in tk.items()])
    assert system.cuda_meets("12.4", "12.4") and system.cuda_meets("12.10", "12.4")
    assert not system.cuda_meets("12.0", "12.4") and not system.cuda_meets("13.0", "12.4")
    assert system.find_system_cuda("", "12.4")["cuda_home"] == "/usr/local/cuda-12.8"        # newest 12.x
    assert system.find_system_cuda("/usr/local/cuda-12.6", "12.4")["cuda_home"] == "/usr/local/cuda-12.6"  # Settings wins
    assert system.find_system_cuda("/usr", "12.4")["cuda_home"] == "/usr/local/cuda-12.8"    # Settings too old
    assert system.find_system_cuda("")["version"] == "13.0"                                  # display: newest of all
    tk.pop("/usr/local/cuda-12.6"); tk.pop("/usr/local/cuda-12.8")
    assert system.find_system_cuda("", "12.4") is None


def test_cancel_before_first_step(envs):
    rep = Reporter()
    rep.cancelled.set()
    m = manifest([{"type": "pip", "packages": ["six"]}])
    if shutil.which("uv") is None:
        pytest.skip("uv not installed")
    from openlift_worker.procs import Cancelled
    with pytest.raises(Cancelled):
        envs.install(m, rep)


def test_when_conditions():
    st = Step(type="pip", when=When(platform=["linux"], torch_variant=["cuda"], gpu_cc_min=8.0))
    assert step_applies(st, platform="linux", torch_variant="cuda", gpu_cc=8.6)
    assert not step_applies(st, platform="linux", torch_variant="cuda", gpu_cc=7.5)
    assert not step_applies(st, platform="windows", torch_variant="cuda", gpu_cc=8.6)
    old = Step(type="pip", when=When(gpu_cc_max=8.0))
    assert step_applies(old, platform="linux", torch_variant="cuda", gpu_cc=None)


def test_unsupported_platform_rejected(envs):
    m = manifest([], platforms=["plan9"])
    with pytest.raises(InstallError, match="not supported"):
        envs.install(m, Reporter())


def test_shipped_manifests_build_pip_commands(envs):
    """Every shipped manifest validates and its torch/pip steps produce sane uv commands."""
    for m in load_manifests().values():
        for st in m.steps:
            if st.type == "torch":
                assert st.torch and st.cuda.startswith("cu")
            if st.type == "pip":
                assert st.packages, f"{m.id}: empty pip step"
            if st.type == "git":
                assert st.url and st.rev and len(st.rev) == 40, f"{m.id}: git steps must pin a full commit"
            if st.type == "pip_local":
                assert st.path
        ctx = {"py": "/x/python", "constraints": "/x/c.txt", "torch_cuda": "cu124", "src": "/src"}
        envs.store.update({"torch_variant": "cuda"})
        cmd = envs._pip_cmd(ctx)
        assert "--extra-index-url" in cmd and "https://download.pytorch.org/whl/cu124" in cmd
        assert cmd[cmd.index("--index-strategy") + 1] == "unsafe-best-match"
        envs.store.update({"torch_variant": "pypi"})


def test_older_python_torch_envs_install_setuptools():
    """PyTorch declares setuptools only for Python 3.12+, yet torch.utils.cpp_extension imports it, and
    gsplat loads its CUDA kernels through that module. uv environments start empty (no setuptools),
    so every tool that pairs PyTorch with an older Python must install it itself (1.1.1 bug: gsplat
    installed and verified fine, then failed on the first training step)."""
    for m in load_manifests().values():
        if not any(st.type == "torch" for st in m.steps):
            continue
        if tuple(int(x) for x in m.python.split(".")[:2]) >= (3, 12):
            continue
        always = [p for st in m.steps if st.type == "pip" and not st.when and not st.no_deps for p in st.packages]
        assert any(p.replace(" ", "").lower().startswith("setuptools") for p in always), \
            f"{m.id} (Python {m.python} + PyTorch) must install setuptools in a pip step that always runs"


def test_top_up_is_not_part_of_the_fingerprint():
    """Adding a top-up package to a released recipe must not mark installed environments outdated
    (1.1.4: einops for TRELLIS.2 would otherwise have forced a 20-minute rebuild)."""
    a = manifest([{"type": "pip", "packages": ["six==1.17.0"]}])
    b = manifest([{"type": "pip", "packages": ["six==1.17.0"]}], top_up=["einops==0.8.2"])
    assert a.fingerprint({"torch_variant": "pypi"}) == b.fingerprint({"torch_variant": "pypi"})


@needs_uv
def test_top_up_adds_packages_to_an_installed_env_without_rebuilding(envs, paths):
    m = manifest([{"type": "pip", "title": "six", "packages": ["six==1.17.0"]}])
    envs.install(m, Reporter())
    installed_at = envs.read_stamp(m)["installed_at"]
    m2 = manifest([{"type": "pip", "title": "six", "packages": ["six==1.17.0"]}], top_up=["einops==0.8.2"])
    assert envs.status(m2)["state"] == "installed" and envs.missing_top_up(m2) == ["einops==0.8.2"]
    lines: list[str] = []
    assert envs.top_up(m2, Reporter(log=lines.append)) == ["einops==0.8.2"]
    assert envs.missing_top_up(m2) == [] and envs.top_up(m2, Reporter()) == []
    stamp = envs.read_stamp(m2)
    assert stamp["installed_at"] == installed_at and stamp["top_up"] == ["einops==0.8.2"]   # same env, not rebuilt
    out = subprocess.run([str(paths.env_python("tiny")), "-c", "import einops, six; print(einops.__version__)"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "0.8.2"
    # a fresh install gets the top-up too, and records it
    envs.uninstall(m2)
    assert envs.install(m2, Reporter())["top_up"] == ["einops==0.8.2"] and envs.missing_top_up(m2) == []
