# Third-party notices

OpenLift Studio is free software under the GNU General Public License v3.0 or later (see LICENSE).

The installer contains only OpenLift's own code and the components listed under *Bundled*. The research
projects and model weights listed under *Installed on demand* are **not** shipped with OpenLift: when you
install a tool in the Models page, OpenLift downloads them from their original publishers (GitHub, PyPI,
Hugging Face) at the pinned versions shown, without modifying them. Each keeps its own licence, which you
accept by installing it. Entries marked **non-commercial** may not be used for commercial work without a
separate licence from their owners.

## Bundled

| Component | Version | Licence |
|---|---|---|
| [uv (bundled package manager)](https://github.com/astral-sh/uv) | 0.11.32 | MIT OR Apache-2.0 |
| [Tauri and its plugins (dialog, opener, single-instance)](https://tauri.app) | 2.x | MIT OR Apache-2.0 |
| [Preact](https://github.com/preactjs/preact) | 10.x | MIT |
| [three.js](https://github.com/mrdoob/three.js) | 0.180.0 | MIT |
| [Spark (Gaussian splat renderer)](https://github.com/sparkjsdev/spark) | 2.4.0 | MIT |
| [Draco decoder](https://github.com/google/draco) (from three.js, `ui/public/draco`) | three.js 0.180.0 copy | Apache-2.0 |
| [Basis Universal transcoder](https://github.com/BinomialLLC/basis_universal) (from three.js, `ui/public/basis`) | three.js 0.180.0 copy | Apache-2.0 |
| [meshoptimizer decoder](https://github.com/zeux/meshoptimizer) (from three.js) | three.js 0.180.0 copy | MIT |
| [JetBrains Mono (via @fontsource)](https://github.com/JetBrains/JetBrainsMono) | 5.x | OFL-1.1 |

Worker runtime (installed into the private Python environment on first start, from PyPI with pinned
hashes — see `worker/requirements-core.txt`): FastAPI / Starlette (MIT / BSD-3-Clause), Uvicorn (BSD-3-Clause), Pydantic (MIT), huggingface_hub (Apache-2.0), psutil (BSD-3-Clause), httpx / httpcore (BSD-3-Clause), anyio (MIT), PyYAML (MIT), tqdm (MPL-2.0 AND MIT), filelock (Unlicense).

## Installed on demand

### Engine exporter (Blender bpy: FBX, USDZ)

| Project | Version | Licence |
|---|---|---|
| [Blender as a Python module (bpy 4.2 LTS)](https://pypi.org/project/bpy/) | 4.2.0 | GPL-3.0 |

### Mesh tools: CAD & game export (OpenCascade, xatlas, CoACD)

| Project | Version | Licence |
|---|---|---|
| [CadQuery](https://github.com/CadQuery/cadquery) | 2.5.2 | Apache-2.0 |
| [OCP (OpenCascade bindings)](https://github.com/CadQuery/OCP) | 7.7.2 | Apache-2.0 / LGPL-2.1 (OCCT) |
| [trimesh](https://github.com/mikedh/trimesh) | 5.2.2 | MIT |
| [xatlas (UV unwrapping)](https://github.com/mworchel/xatlas-python) | 0.0.11 | MIT |
| [CoACD (convex decomposition)](https://github.com/SarahWeiii/CoACD) | 1.0.14 | MIT |

### Parametric CAD from shape (cadrille) — experimental — **non-commercial parts**

The cadrille weights are CC BY-NC 4.0: non-commercial use only.

| Project | Version | Licence |
|---|---|---|
| [cadrille (ICLR 2026)](https://github.com/col14m/cadrille) | d72acc6 (2026-09-01) | Apache-2.0 |
| [Qwen2-VL-2B-Instruct (processor files)](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) | — | Apache-2.0 |

| Weights | Source | Licence |
|---|---|---|
| cadrille RL fine-tuned weights | [maksimko123/cadrille-rl](https://huggingface.co/maksimko123/cadrille-rl) | CC BY-NC 4.0 (**non-commercial**) |
| Qwen2-VL-2B-Instruct tokenizer/processor files | [Qwen/Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) | Apache-2.0 |

### Video → 4D Gaussian splat (4DGaussians) — **non-commercial parts**

The CUDA rasterizer and simple-knn are under Inria's research/evaluation licence: fine for non-commercial museum use, not for commercial products.

| Project | Version | Licence |
|---|---|---|
| [4DGaussians (CVPR 2024)](https://github.com/hustvl/4DGaussians) | 843d5ac (2024-10-27) | Apache-2.0 |
| [depth-diff-gaussian-rasterization](https://github.com/ingra14m/depth-diff-gaussian-rasterization) | e495066 | Inria Gaussian-Splatting License (non-commercial) |
| [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn) | 44f7642 | Inria Gaussian-Splatting License (non-commercial) |

### Gaussian splat trainer (gsplat)

| Project | Version | Licence |
|---|---|---|
| [gsplat](https://github.com/nerfstudio-project/gsplat) | 1.5.3 | Apache-2.0 |
| [scikit-image (marching cubes)](https://github.com/scikit-image/scikit-image) | 0.25.2 | BSD-3-Clause |

### 2D → stereo 3D video (iw3)

Depth model licences differ: the Small models are Apache-2.0; ZoeDepth is MIT.

| Project | Version | Licence |
|---|---|---|
| [nunif / iw3](https://github.com/nagadomi/nunif) | 210578f (2026-11-26) | MIT |
| [Depth Anything V2 Small / Video Depth Anything Small](https://github.com/DepthAnything) | — | Apache-2.0 |

| Weights | Source | Licence |
|---|---|---|
| iw3 stereo warping models (row_flow v3) | upstream release | MIT |
| Depth Anything V2 Small | upstream release | Apache-2.0 |
| Video Depth Anything Small (flicker-free video depth) | upstream release | Apache-2.0 |
| ZoeDepth N (indoor-tuned, larger) (optional) | upstream release | MIT |

### LichtFeld Studio (optional external engine) (external program you install yourself)

| Project | Version | Licence |
|---|---|---|
| [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) | tested against fce11b2 (2026-12-02) | GPL-3.0 |

### Camera solver (COLMAP + FFmpeg)

| Project | Version | Licence |
|---|---|---|
| [COLMAP / pycolmap](https://github.com/colmap/colmap) | 4.2.1 | BSD-3-Clause |
| [FFmpeg via imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | 0.8.2 | BSD-2-Clause (wrapper), LGPL/GPL (FFmpeg binary) |
| [OpenCV](https://github.com/opencv/opencv-python) | 5.1.0.95 | Apache-2.0 |

### Image → textured 3D mesh (TRELLIS.2) — **non-commercial parts**

The DINOv3 encoder is gated on Hugging Face: accept Meta's licence once and add a Hugging Face token in Settings. nvdiffrast (used to bake textures) is under NVIDIA's Source Code License, which allows non-commercial use only; ask NVIDIA for a commercial licence.

| Project | Version | Licence |
|---|---|---|
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | 75fbf01 (2026-06-05) | MIT |
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | v0.4.0 | NVIDIA Source Code License |
| [CuMesh / FlexGEMM / nvdiffrec renderutils](https://github.com/JeffreyXiang) | pinned commits | MIT / NVIDIA |

| Weights | Source | Licence |
|---|---|---|
| TRELLIS.2-4B (flow models + decoders) | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) | MIT |
| TRELLIS sparse-structure decoder | [microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) | MIT |
| DINOv3 ViT-L/16 image encoder (gated) | [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | DINOv3 License |
| BiRefNet background remover (open) | [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | MIT |
| BRIA RMBG-2.0 background remover (gated, non-commercial) (optional) | [briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) | CC BY-NC 4.0 (**non-commercial**) |
| TRELLIS.2 texturing extras (shape encoder) (optional) | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) | MIT |

### Image → detailed mesh (TripoSG, by Tripo) — **non-commercial parts**

Background removal uses BRIA RMBG-1.4 (non-commercial licence), as in TripoSG's own scripts. For commercial work, give it images that already have a transparent background: RMBG is then skipped.

| Project | Version | Licence |
|---|---|---|
| [TripoSG (VAST / Tripo)](https://github.com/VAST-AI-Research/TripoSG) | fc5c409 (2025-04-18) | MIT |
| [diso (iso-surface extraction)](https://github.com/SarahWeiii/diso) | 0.1.4 | Apache-2.0 |
| [BRIA RMBG-1.4 (background removal)](https://huggingface.co/briaai/RMBG-1.4) | — | bria-rmbg-1.4 (non-commercial) |

| Weights | Source | Licence |
|---|---|---|
| TripoSG 1.5B weights | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) | MIT |
| RMBG-1.4 background remover | [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) | bria-rmbg-1.4 (**non-commercial**) |

### Image → Gaussian splat (TripoSplat)

| Project | Version | Licence |
|---|---|---|
| [TripoSplat](https://github.com/VAST-AI-Research/TripoSplat) | d8db9e0 (2026-08-13) | MIT |

| Weights | Source | Licence |
|---|---|---|
| TripoSplat weights (incl. DINOv3-H, Flux.2 VAE encoder, BiRefNet) | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat) | MIT |

### Auto-rigging (UniRig, by Tripo)

| Project | Version | Licence |
|---|---|---|
| [UniRig (SIGGRAPH 2025, Tsinghua + Tripo)](https://github.com/VAST-AI-Research/UniRig) | 6793c66 (2026-06-04) | MIT |
| [Blender as a Python module (bpy 4.2 LTS)](https://pypi.org/project/bpy/) | 4.2.0 | GPL-3.0 |

| Weights | Source | Licence |
|---|---|---|
| UniRig skeleton + skinning checkpoints | [VAST-AI/UniRig](https://huggingface.co/VAST-AI/UniRig) | MIT |
