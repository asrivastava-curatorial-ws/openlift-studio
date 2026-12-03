# Changelog

## 1.2.0 — 2026-12-03

- **The viewer opens files from anywhere**, not only OpenLift's own results:
  - **CAD**: STEP (with its colours and part names), IGES and BREP are converted once to a cached
    preview in the CAD tool's environment (OpenCascade) and shown in mm, Z up, with solids, faces and
    size. STEP results of CAD jobs now have a **View** button. Needs the CAD tool installed.
  - **USD / USDZ, .blend, Alembic** are converted once with Blender (needs the Blender tool).
  - **FBX, Collada (.dae), 3MF, VRM** are drawn directly, with skeletons and animation.
  - **OBJ** uses its `.mtl` materials and textures; **glTF** with separate `.bin`/texture files works;
    **Draco, meshopt and KTX2-compressed glTF** decode offline (decoders ship with the app).
  - Previews are cached in `<storage>/cache/previews` and redone when the file changes.
- **Where model weights come from is now configurable** (Models → link button next to a weight
  file): another Hugging Face repository (e.g. when one has moved or is gated), a revision, or a
  mirror server, per model. Files downloaded from elsewhere are also linked under the original name,
  so tools that load them by name offline still find them. Reset returns to the default.
- **Use files you downloaded yourself**: “Use files from a folder…” takes the repository's files from
  a folder (browser download, `git lfs` clone, `hf download --local-dir`, or a `models--…` cache
  folder from another computer), checks them (Git LFS pointers are refused with a clear message) and
  links or copies them into the storage folder.
- A failed weight download now suggests these two options.
- Removing or replacing weights also frees what the old download left in the cache.

## 1.1.5 — 2026-12-03

- **Fixed: model downloads from the desktop app failed** with `No module named 'openlift_worker'`.
  The app starts its worker with `python -I` and the worker's folder put on `sys.path`; the download
  helper was started as `python -m openlift_worker.hfget`, which only works where the package is
  installed (source checkouts, the GPU smoke test). It is now started the same way as the worker.
  Every download through the app was affected since 1.0.0; downloads made by the smoke test were not.
  A new test downloads with a Python that does not have OpenLift installed, as the app does.

## 1.1.4 — 2026-12-03

- **TRELLIS.2 ran into a missing package:** BiRefNet's remote code (its background remover) imports
  `einops`. New `top_up` field in tool recipes: small packages added after a release, installed by
  the next job in seconds instead of rebuilding the environment (they are not part of the
  fingerprint; fresh installs add them after the steps). TRELLIS.2 gets `einops==0.8.2` this way.
- Confirmed on the workstation with 1.1.3: TRELLIS.2 builds with CUDA 12.6 (CuMesh, FlexGEMM and
  o-voxel compile), and its models load offline by repo id (the `refs/main` repair works).

## 1.1.3 — 2026-12-03

Fixes from the first full GPU smoke test (RTX A4000, Kubuntu 24.04), where 7 of 10 pipelines passed.

- **TRELLIS.2 install:** CuMesh failed to compile because OpenLift accepted Ubuntu's apt CUDA 12.0
  (`/usr/bin/nvcc`) for a build that needs CUDA 12.4 (its CUB lacks the radix-sort decomposer API).
  A toolkit older than a tool's declared version is now skipped, the newest suitable one is used,
  and if there is none the error names what was found and gives the commands to add CUDA 12.6.
- The "private CUDA toolkit from pip" fallback is gone: NVIDIA's pip packages ship `ptxas` but not
  `nvcc`, so it could never compile anything. The README said otherwise; it now gives the real
  requirement (CUDA 12.4 or a newer 12.x).
- **video → 4D splat:** `points3D.txt` was written with NumPy 2 reprs (`np.float64(4.30…)`), which
  4DGaussians cannot read. Plain numbers again; a unit test runs the writer under NumPy 2. The same
  repr leaked into cadrille's editable `part.py` (`cq.Vector(np.float64(…))`); fixed the same way.
- **Auto-rig (UniRig):** two problems. Its transformer layout is read from `facebook/opt-350m`
  (config file only), which was never downloaded; it is now a small required download. And weights
  were stored by exact commit, which leaves no `refs/main` in the Hugging Face cache, so code that
  loads by repo id offline (UniRig's checkpoints, TRELLIS.2's DINOv3 and BiRefNet) found nothing.
  Downloads now record the branch, and weights downloaded earlier are repaired at start-up without
  downloading them again.
- UniRig's `extract.sh` runs `pip install psutil`; with no pip in its environment that reached the
  first pip on PATH (e.g. a conda base environment). A no-op `pip` now comes first for UniRig.
- Clearer failures everywhere: a failed install shows the first compiler errors (they used to scroll
  far above the end of the log), a failed tool step shows its exception line instead of only
  "python exited with code 1", UniRig reports its own errors (its scripts always exit 0), and a Git
  LFS pointer given as a model is recognised. The CLI prints every job's folder and log path.
- GPU smoke test: the summary gives each failure's reason, the last lines of a failed job's log go
  into the smoke log, the misleading "gated DINOv3?" hint only appears for gated downloads, and the
  UniRig test downloads the real `giraffe.glb` (the clone only has its Git LFS pointer) and checks it
  against the pointer's sha256.

## 1.1.2 — 2026-12-03

- Fixed: splat training stopped at its first step with `No module named 'setuptools'`. gsplat loads
  its prebuilt CUDA kernels through `torch.utils.cpp_extension`, which imports setuptools; PyTorch
  declares that only for Python 3.12+, and tool environments start empty. The gsplat environment now
  installs it, and gsplat's install check loads the CUDA kernels, so a problem like this fails the
  install instead of the first job.
- The same fix, before anyone hit it, for **cadrille** and **UniRig** (also PyTorch on Python
  3.10/3.11). A new test makes it a rule for every such tool.
- After updating, those tools show *update available*: Models → Update rebuilds them from the
  download cache (a minute or two). A job that needs an outdated tool now says "needs an update"
  instead of "not installed", and the GPU smoke test updates it by itself.
- The source archive no longer ships Python build leftovers (`*.egg-info`).

## 1.1.1 — 2026-12-03

- Fixed: installing the **gsplat** splat trainer failed with "No solution found when resolving
  dependencies" (`plyfile 1.1.5` needs numpy 2, the environment was pinned below 2). OpenLift does
  not use plyfile there, so it is gone, and numpy is allowed up to 2.2 — the combination the
  integration tests run with.
- Fixed the same kind of conflict, before anyone hit it, in **4DGaussians** (plyfile 1.1.3, which
  works with its numpy 1.26) and **TripoSG** (OpenCV 4.11, which works with its numpy 1.26).
- New check, also run in CI: `scripts/check_manifests.py` resolves every tool's pinned
  dependencies for Linux and Windows without installing anything.
- GPU smoke test follows the storage folder: tools and example models are found there, test photos
  and the log go to `<storage>/smoke-test`, and `cad` / `game` can be tested on their own.

## 1.1.0 — 2026-12-03

- **Storage folder** (Settings → Storage, or `openlift storage --move-to FOLDER`): keep tool
  environments, Python runtimes, model weights, download caches and job results on any drive.
  Changing it moves what is already there — environments are repaired for their new location and
  re-checked, links and hard links are kept, and a failure or cancel before the switch rolls back
  completely — or starts fresh there, or reuses an existing OpenLift storage folder (e.g. after a
  system reinstall or when the drive is mounted elsewhere). An unplugged storage drive is detected
  and reported instead of silently filling the system disk.
- Compiler and JIT caches (PyTorch extensions, Triton, XDG cache) now live in the storage folder
  instead of `~/.cache` and `~/.triton`.
- Fixed: relative `--data-dir` / `--adapters-dir` paths on the command line made jobs fail.

## 1.0.0 — 2026-12-02

First release.

- Ten tools in one app: photos/video → Gaussian splat (gsplat or LichtFeld Studio) with optional mesh,
  CAD and game export; video → 4D splat (4DGaussians); image → textured mesh (TRELLIS.2); image →
  detailed mesh (TripoSG); image → splat (TripoSplat); 2D → stereo SBS/VR180/anaglyph (iw3); mesh →
  coloured STEP/STL/OBJ; parametric CadQuery CAD (cadrille); game-ready assets for Godot, Unity and
  Unreal (LODs, collision, baked textures, FBX/USDZ); auto-rigging (UniRig).
- Models page: per-tool isolated environments, pinned upstream commits, one-time weight downloads
  from the original publishers, licence and VRAM hints; offline after setup.
- Job queue with live progress, logs, cancel/re-run, and a viewer for splats, 4D sequences, meshes
  (LODs, collision hulls, skeletons), point clouds, stereo video, images and code.
- Desktop shell (Tauri 2) for Linux and Windows; browser mode for headless machines.
