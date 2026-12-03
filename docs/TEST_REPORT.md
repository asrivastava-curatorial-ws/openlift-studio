# Test report — OpenLift Studio

## 1.2.0 (2026-12-03): viewer for files from anywhere; model sources

- **Converters** (`adapters/cad_preview.py`, `adapters/blender_preview.py`), run in environments built
  from the shipped `cad` and `blender` recipes (unchanged, so installed tools are not rebuilt): a
  coloured two-part STEP assembly (colours kept), STEP/IGES/BREP parts, a 5,120-face STEP (8.6 s), a
  broken STEP (clean error), and USDZ/USDA/.blend/Alembic monkeys (materials kept).
- **Worker suite: 73 passed**, 3 skipped (the opt-in CPU integration runs). New: preview service
  (routing, errors, cache, edited file redone, real conversions with `OPENLIFT_PREVIEW_ENVS`),
  source validation, download from another repository found offline under the original id (also
  after copying the cache elsewhere: links are relative), switching back frees the mirror copy,
  pinned-commit case, folder import (repository layout and a `models--…` cache folder, `.git` and
  unrelated files skipped, independent of the source folder, re-import replaces), refusals (empty
  folder, Git LFS pointer, tool-fetched weights), API endpoints, Settings save keeps model sources.
- **Browser test** (`tests/ui/viewer_formats.py`, Chrome, against the built UI): **16/16** —
  STEP, IGES, BREP, USDZ, .blend, Alembic, FBX, Collada, 3MF, OBJ with `.mtl` texture (texture
  checked in the rendered pixels), glTF with external buffers and GLB each rendered with the expected
  info rows and no console errors; Models → source saved, reset, weights imported from a folder.
- Not tested with real files: Draco/meshopt/KTX2-compressed glTF (no encoder available here); the
  decoders are three.js's own and ship in the app.

## 1.1.5 (2026-12-03): downloads from the desktop app

Reported from the workstation: downloading UniRig's new config file from the app failed at once with
`ModuleNotFoundError: No module named 'openlift_worker'`. Reproduced with the installed 1.1.4 package:
a core runtime built from its `requirements-core.txt`, the worker started exactly as the app starts it
(`python -I`, package folder on `sys.path`), and a fake Hugging Face Hub; the same error. With 1.1.5
installed the same command downloads the file. New unit test: a download with a Python that has
`huggingface_hub` but not OpenLift, run from a neutral folder (it fails on the 1.1.4 command with the
same error). Worker suite: **62 passed**, 3 skipped (the opt-in CPU integration runs).

## 1.1.4 (2026-12-03): TRELLIS.2 builds; one package was missing

The workstation re-run with 1.1.3 built TRELLIS.2 with CUDA 12.6 (CuMesh, FlexGEMM and o-voxel
compiled, the check passed) and downloaded its weights, including the gated DINOv3. The model files
were then found offline by repo id, which confirms the `refs/main` repair from 1.1.3 on the real
machine. Generation stopped at `ImportError: ... requires ... einops` from BiRefNet's remote code.

A static scan of everything the TRELLIS.2 adapters can import (including imports inside functions,
across TRELLIS.2 and o-voxel) found no other missing package: `matplotlib` and `lpips` appear only in
training code, and `spconv`, `torchsparse`, `xformers` and FlashAttention 3 are optional backends.
`einops==0.8.2` is added through the new `top_up` recipe field. Tests: a top-up does not change the
fingerprint; it is added to an installed environment without rebuilding it (same `installed_at`,
package importable, recorded in the stamp, a second call does nothing) and to fresh installs; a job
tops up its tool before running and reports a clear error when that fails (e.g. offline).
Worker suite: **61 passed**, 3 skipped (the opt-in CPU integration runs), contract tests included.

## 1.1.3 (2026-12-03): fixes from the first full GPU smoke test

The workstation run of `scripts/gpu_smoke_test.sh` (RTX A4000 16 GB, driver 580, Kubuntu 24.04,
gcc 13.3) passed 7 of 10 pipelines: photos → splat + mesh + CAD + Godot + FBX/USDZ (PSNR 31.6 dB,
which also confirms the 1.1.2 gsplat fix on a GPU), TripoSG, TripoSplat, iw3 stereo, coloured STEP,
cadrille and the Unreal export. The three failures, diagnosed from the job logs:

- **TRELLIS.2 install** — `Using CUDA toolkit 12.0 at /usr`: Ubuntu's apt toolkit was accepted for a
  CUDA 12.4 build, and CuMesh's `clean_up.cu` (radix sort with a decomposer, `cuda::std::tuple`)
  needs a newer CUB. Toolkit selection now requires the step's version (unit tests with mocked
  toolkits: 12.0 skipped, newest 12.x chosen, Settings honoured when it qualifies, CUDA 13 excluded).
  The pip "private toolkit" was checked and removed: the `nvidia-cuda-nvcc-cu12` wheels 12.4.131,
  12.6.85, 12.8.93 and 12.9.86 contain `ptxas` but no `nvcc`. **Not verified here:** compiling CuMesh
  with CUDA 12.6 needs the workstation (this sandbox has no usable nvcc).
- **video → 4D splat** — `ValueError: could not convert string to float: 'np.float64(4.30…)'`:
  `points3D.txt` was written with NumPy 2 reprs. Fixed; a unit test writes the files under NumPy 2
  and parses them the way 4DGaussians does, and a contract test reads them with 4DGaussians' own
  `colmap_loader` (it failed on the 1.1.2 writer). The same repr in cadrille's `part.py` is fixed
  and guarded by a test.
- **auto-rig (UniRig)** — the example `giraffe.glb` was a Git LFS pointer, `facebook/opt-350m`'s
  config was never downloaded, and weights stored by commit had no `refs/main`, so loading by repo
  id offline failed. Tests: a download through a fake Hub makes `try_to_load_from_cache` work, a
  1.1.2-style cache is repaired without downloading (and a start-up of the CLI repaired one, after
  which `hf_hub_download("VAST-AI/UniRig", …)` worked with `HF_HUB_OFFLINE=1`); the smoke test's
  download of the real giraffe matched the pointer's sha256 (9a947cae…).

Error reporting: tests cover the first-compiler-error summary of failed installs (ninja's bare
`FAILED: [code=2]` skipped, `-Wno-error` and `error_handling.cpp` not mistaken for errors), the
exception line of a failed tool step, coloured UniRig output, and Git LFS pointer detection.
Worker suite: **58 passed**, 3 skipped (the opt-in CPU integration runs), contract tests included.
Packaged app: the 1.1.2 deb upgraded to 1.1.3, desktop test **8/8**.

## 1.1.2 (2026-12-03): setuptools missing from the gsplat environment

The GPU smoke test on the user's RTX A4000 installed gsplat fine and then failed on the first
training step: gsplat's kernel loader imports `torch.utils.cpp_extension`, which imports setuptools,
which a fresh uv environment does not have (PyTorch declares it only for Python 3.12+). The install
check imported `gsplat` only, which loads its kernels lazily, so it passed.

Reproduced here with an environment built step by step like the manifest: Python 3.10 from uv,
PyTorch 2.4.1 (from PyPI; the CUDA index is unreachable from this sandbox), the official gsplat
1.5.3 `+pt24cu124` wheel and the libraries step. The old check passed and the first kernel load
failed with the user's exact error. With setuptools 79.0.1 added, the new check passes, the prebuilt
`gsplat/csrc.so` loads, and all 29 imports in the gsplat adapters (including those inside functions)
succeed. A new rule test flags every tool that pairs PyTorch with Python < 3.12 without setuptools:
on 1.1.1 it flags gsplat, cadrille and UniRig, on 1.1.2 none. `scripts/check_manifests.py` resolves
the three changed tools for Linux and Windows. Jobs that need an outdated tool now ask for an update
(new engine test). Worker suite: **51 passed**, 3 skipped (the opt-in CPU integration runs), contract
tests included against the pinned upstream checkouts. Packaged app: the 1.1.1 deb upgraded to 1.1.2,
desktop test **8/8** (runtime bootstrap, every page, splat viewer in WebKitGTK, clean exit); a data folder
with install stamps written by 1.1.1 shows gsplat as *outdated* (rebuilt on update) and cad as
*installed* (kept).

## 1.1.1 (2026-12-03): dependency fix

A user's install of the gsplat tool failed on dependency resolution. That path was never resolved
against the real package index during testing here (installs used hand-built environments because
the PyTorch CUDA index was unreachable). New check `scripts/check_manifests.py` now resolves every
tool's full pinned dependency set with uv for Linux (manylinux 2.35) and Windows: it reproduced the
failure, found two more environments with the same problem (4DGaussians, TripoSG), and passes for
all 18 tool/platform combinations after the fixes. It runs in CI. Worker suite: **49 passed**.

## 1.1.0 (2026-12-03): storage folder

| Suite | What it does | Result |
|---|---|---|
| Worker suite | everything below in 1.0.0, plus 12 storage tests: target rules, space check, a real uv environment (console scripts, `.pth` source paths, an absolute symlink like the private CUDA toolkit, a file hard-linked with the uv cache, Hugging Face snapshot links, a finished job) moved by copy and by rename and back; rollback after a disk-full error; cancel; a tool whose check fails is marked for reinstall; unplugged drive reported and never recreated; start fresh + delete old; reusing a storage folder from a new data folder at a new mount point; API + engine guard rails | **49 passed** |
| Integration, CPU, real data | the three 1.0.0 pipelines, re-run on the new code | **3 / 3** |
| Browser UI | the 27 checks of 1.0.0 | **27 / 27** |
| Storage in the browser UI | Settings → Storage → Change… → move tools, weights, caches and results to another folder through the UI; a moved splat opens in the viewer; a new CAD job runs from the moved tools and saves into the new folder; move back; the temporary folder disappears; unplugged-drive banner and "storage offline" badges | **11 / 11** |
| Real tool, real move | the 1.1 GB CAD environment installed earlier by the packaged app, sharing its Python folder with the app's own runtime: copied to another folder (1.4 GB), checked, a CAD job run from it, then moved back by rename and run again | **pass** |
| Desktop app `.deb`, upgraded over 1.0.0 | the 1.0.0 data folder (with the CAD tool) opens in 1.1.0 (runtime re-synced), then the packaged worker moves the storage from inside the app: tools pass their check, Settings follows live, a job runs from the moved tool, storage moves back, worker exits with the app | **15 / 15** |
| Desktop app `.AppImage` | fresh first start, all pages, splat viewer | **8 / 8** |

## 1.0.0 (2026-12-02)

Build and test machine: Ubuntu 24.04 x86_64, 2 CPU cores, 7 GB RAM, **no GPU**. Hugging Face and the
PyTorch wheel index were not reachable from it, so everything that needs a CUDA GPU or Hugging Face
weights was checked statically (contract tests) and is covered by `scripts/gpu_smoke_test.sh` for a
real workstation.

| Suite | What it does | Result |
|---|---|---|
| Worker unit / API / environments / downloads | job engine, queues, cancel/re-run, settings & token handling, file-serving rules, screenshot endpoint, real `uv` environment installs, Hugging Face downloads against a mock hub | **28 passed** |
| Contract tests | every function, argument, flag and file the adapters use exists at the pinned upstream commits (TRELLIS.2, TripoSplat, TripoSG, UniRig, nunif/iw3, 4DGaussians, LichtFeld Studio, cadrille); sources fetched fresh with `scripts/fetch_upstream.sh` | **9 / 9** |
| Integration, CPU, real data (13 min) | 11 Sceaux-castle photos → COLMAP (11/11 registered, 0.36 px) → gsplat training with the reference rasterizer (PSNR 16.8 dB after 300 steps) → mesh → coloured STEP → Unity package (3 LODs, convex collider, baked textures checked for real colour) → FBX/USDZ via Blender; closed box → watertight solid STEP at 300 mm; iw3 stereo video | **3 / 3** |
| Browser UI (Chrome, WebGL via SwiftShader) | every page; viewer for splat (opens at a photo viewpoint, camera stepping), mesh, Z-up STL, point cloud, Unity LODs, Godot collision hulls, 4D playback, stereo video, JSON; screenshot saving; settings round-trip; a mesh → CAD job started from the UI runs to completion | **27 / 27** |
| Desktop app `.deb` (WebKitGTK, tauri-driver, Xvfb) | fresh first start: private Python runtime built with the bundled uv (6 s), worker start + token hand-over, live event stream, all pages, Spark splat viewer inside the desktop webview (CSP, WebAssembly, workers), worker exits with the app | **8 / 8** |
| Desktop app `.AppImage` | same checks, fresh data folder (10 s first start) | **8 / 8** |
| Packaged worker + bundled uv | installed the CAD tool from PyPI (1.1 GB environment) and ran mesh → CAD: 500 mm STEP with 5,704 coloured faces | **pass** |

## Fixed during testing

- Vertex colours were dropped on the way splat → mesh → CAD/game once the mesh GLB carried a
  material (trimesh drops `COLOR_0` when flattening scenes); colours are now kept and the
  integration test asserts coloured STEP faces and non-flat baked textures.
- Meshes without a material showed as dark chrome (glTF's default material is fully metallic):
  exported GLBs now carry a matte material and normals, and the viewer treats material-less files
  the same way.
- WebKitGTK could leave the first event stream closed for good, so the desktop UI showed
  "reconnecting…": the stream is now re-created when closed or not open within 5 s, and jobs are
  reloaded after every reconnect.
- Desktop shell: data-folder code that would not have compiled on Windows; bundled uv renamed to
  `openlift-uv` so the `.deb` cannot clash with a system `uv`; licence flags for TRELLIS.2
  (nvdiffrast) and TripoSG (RMBG-1.4) corrected to non-commercial.

## Not covered here — run on the GPU workstation

```bash
scripts/gpu_smoke_test.sh            # installs each tool once, runs one small real job per pipeline
```

It covers TRELLIS.2, TripoSG (+ TRELLIS.2 texturing), TripoSplat, 4DGaussians, cadrille, UniRig,
gsplat with real CUDA kernels, iw3 on GPU, and the Hugging Face downloads. The Windows installer
is built by the GitHub Actions workflow; the tools that are Linux-only upstream (TRELLIS.2,
TripoSG, UniRig, 4DGaussians) are marked unsupported there.
