"""Auto-rig a mesh with Tripo's open-source UniRig (MIT), through its own inference scripts.

Environment: unirig (Linux). Runs, unmodified and in order:
  launch/inference/generate_skeleton.sh → generate_skin.sh → merge.sh
Outputs: rigged_path (GLB with skeleton + skin weights), rigged_fbx
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import _ol

STAGES = [("skeleton", 0.05, 0.45), ("skin", 0.45, 0.85), ("merge", 0.85, 0.98)]


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    root = spec.src / "UniRig"
    src = None
    if spec.inputs.get("mesh") or spec.inputs.get("character"):
        src = (spec.input_list("mesh") or spec.input_list("character"))[0]
    elif spec.outputs.get("mesh_path"):
        src = Path(spec.outputs["mesh_path"])
    if src is None or not src.exists():
        _ol.fail("No mesh to rig.")
    if _ol.lfs_pointer(src):
        _ol.fail(f"{src.name} is a Git LFS pointer, not a 3D model (the repository was cloned without git-lfs). "
                 "Use the real file, e.g. download it from the repository's web page.")
    import torch
    if not torch.cuda.is_available():
        _ol.fail("PyTorch cannot see a CUDA GPU.")
    cc = torch.cuda.get_device_capability(0)
    if cc[0] < 8:
        _ol.fail("UniRig needs an Ampere (RTX 30xx / A-series) or newer GPU because it uses flash-attention.")
    work = spec.step_dir
    # UniRig's scripts work on paths relative to the repo; give them a clean copy of the input.
    inp = work / f"input{src.suffix.lower()}"
    shutil.copyfile(src, inp)
    skel, skin = work / "skeleton.fbx", work / "skin.fbx"
    od = spec.out_dir("rig")
    rigged = od / f"{src.stem.replace('_textured', '')}_rigged.glb"
    seed = str(int(p.get("seed", 12345)))
    # UniRig's extract.sh runs `pip install psutil`. With no pip in this environment that would reach
    # whatever pip comes first on PATH (e.g. a conda base environment) and change it, so put a no-op
    # pip first: this tool's packages are pinned at install time.
    shim = work / ".openlift-bin"
    shim.mkdir(exist_ok=True)
    for name in ("pip", "pip3"):
        f = shim / name
        f.write_text("#!/bin/sh\necho \"OpenLift: skipped 'pip $*' (packages are pinned at install time)\" >&2\nexit 0\n")
        f.chmod(0o755)
    env = dict(os.environ, PATH=str(shim) + os.pathsep + os.environ.get("PATH", ""))
    cmds = [
        ["bash", "launch/inference/generate_skeleton.sh", "--input", str(inp), "--output", str(skel), "--seed", seed],
        ["bash", "launch/inference/generate_skin.sh", "--input", str(skel), "--output", str(skin)],
        ["bash", "launch/inference/merge.sh", "--source", str(skin), "--target", str(inp), "--output", str(rigged)],
    ]
    for (name, f0, f1), cmd in zip(STAGES, cmds):
        _ol.progress(f0, {"skeleton": "Predicting skeleton", "skin": "Predicting skinning weights",
                          "merge": "Merging rig with the original mesh"}[name])
        stage = _ol.StageProgress(f0, f1)

        def on_line(line: str, cr: bool, stage: _ol.StageProgress = stage) -> None:
            stage.feed(line)

        code = _ol.run(cmd, cwd=root, env=env, on_line=on_line, check=False)
        expect = {"skeleton": skel, "skin": skin, "merge": rigged}[name]
        if not expect.exists():
            # UniRig's launch scripts end with `echo done`, so the exit code is 0 even when a stage failed:
            # report the stage's own error instead.
            out = _ol.recent_output()
            if name == "skeleton" and any("0 models processed" in ln for ln in out):
                why = next((ln for ln in out if ln.startswith("Error:")), "")
                _ol.fail(f"UniRig could not read {src.name}" + (f" ({why})" if why else "") + ".")
            _ol.fail(f"UniRig {name} stage produced no output ({expect.name}){_ol.error_hint(out)}")
        if code != 0:  # bpy may crash during interpreter teardown after writing its output
            _ol.log(f"UniRig {name} stage exited with {code} after writing {expect.name}; continuing")
    shutil.copyfile(skin, od / "skin.fbx")
    _ol.artifact("mesh", rigged, "Rigged model (GLB, skeleton + skin)", up="+Y", rigged=True)
    _ol.artifact("file", od / "skin.fbx", "Rig (FBX, skinned)")
    _ol.output("rigged_path", str(rigged))
    _ol.output("mesh_path", str(rigged))
    _ol.progress(1.0, "Rig ready")


if __name__ == "__main__":
    main()
