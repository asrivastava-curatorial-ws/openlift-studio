# Third-party notices

OpenLift Studio is free software under the GNU General Public License v3.0 or later (see LICENSE).

The installer contains only OpenLift's own code and the components listed under *Bundled*. The research
projects and model weights listed under *Installed on demand* are **not** shipped with OpenLift: when you
install an engine in the Engines page, OpenLift downloads them from their original publishers (GitHub, PyPI,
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
| [Draco decoder](https://github.com/google/draco) | three.js 0.180.0 copy | Apache-2.0 |
| [Basis Universal transcoder](https://github.com/BinomialLLC/basis_universal) | three.js 0.180.0 copy | Apache-2.0 |
| [meshoptimizer decoder](https://github.com/zeux/meshoptimizer) | three.js 0.180.0 copy | MIT |
| [JetBrains Mono (via @fontsource)](https://github.com/JetBrains/JetBrainsMono) | 5.x | OFL-1.1 |
| [Noto Sans, Noto Sans Devanagari, Noto Sans Kannada (exhibit viewer, via @fontsource)](https://github.com/notofonts) | 5.x | OFL-1.1 |
| [YuNet face detector (keeps photos of people from being redrawn)](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | 2023mar | MIT |

Worker runtime (installed into the private Python environment on first start, from PyPI with pinned
hashes — see `worker/requirements-core.txt`): FastAPI / Starlette (MIT / BSD-3-Clause), Uvicorn (BSD-3-Clause), Pydantic (MIT), huggingface_hub (Apache-2.0), psutil (BSD-3-Clause), httpx / httpcore (BSD-3-Clause), anyio (MIT), PyYAML (MIT), tqdm (MPL-2.0 AND MIT), filelock (Unlicense).

## Installed on demand

### Text → song (ACE-Step 1.5)

ACE-Step's model card allows commercial use of the music you generate and says it was trained on licensed, royalty-free and synthetic music. As with any generator, check a song does not closely imitate an existing one before publishing it.

| Project | Version | Licence |
|---|---|---|
| [ACE-Step 1.5 (ACE Studio, StepFun)](https://github.com/ACE-Step/ACE-Step-1.5) | 2e59c9d (2026-12-14) | MIT |
| [nano-vllm (bundled with ACE-Step, LM backend)](https://github.com/GeeeekExplorer/nano-vllm) | 0.2.0 | MIT |
| [FlashAttention (prebuilt wheel, as ACE-Step's lock file uses)](https://github.com/mjun0812/flash-attention-prebuild-wheels) | 2.8.3 (cu128, torch 2.10, CPython 3.11) | BSD-3-Clause |
| [ACE-Step 1.5 weights (DiT, VAE, 5 Hz planner LM)](https://huggingface.co/ACE-Step/Ace-Step1.5) | — | MIT |
| [Qwen3-Embedding-0.6B (text encoder, inside ACE-Step's download)](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | — | Apache-2.0 |

| Weights | Source | Licence |
|---|---|---|
| ACE-Step 1.5: turbo DiT, VAE, 1.7B planner LM, text encoder | [ACE-Step/Ace-Step1.5](https://huggingface.co/ACE-Step/Ace-Step1.5) | MIT (its Qwen3-Embedding-0.6B text encoder: Apache-2.0) |
| 0.6B planner LM, for 6–12 GB GPUs (optional) | [ACE-Step/acestep-5Hz-lm-0.6B](https://huggingface.co/ACE-Step/acestep-5Hz-lm-0.6B) | MIT |
| XL turbo DiT (4B): higher quality, 16 GB GPUs with offload (optional) | [ACE-Step/acestep-v15-xl-turbo](https://huggingface.co/ACE-Step/acestep-v15-xl-turbo) | MIT |
| XL SFT DiT (4B): best quality (optional) | [ACE-Step/acestep-v15-xl-sft](https://huggingface.co/ACE-Step/acestep-v15-xl-sft) | MIT |
| Planner 4B (largest) (optional) | [ACE-Step/acestep-5Hz-lm-4B](https://huggingface.co/ACE-Step/acestep-5Hz-lm-4B) | MIT |

### Video → animated 3D model (ActionMeshV2) — **non-commercial parts**

Meta's FAIR Noncommercial Research License allows non-commercial research, development and education only, and covers what you make with it: animations from this engine may not be used for commercial advantage or payment. It also requires following the FAIR Acceptable Use Policy. Check before using its animations in a ticketed gallery, a product or anything sold.

| Project | Version | Licence |
|---|---|---|
| [ActionMeshV2 (Meta Reality Labs, UCL)](https://github.com/facebookresearch/ActionMeshV2) | faa3d3c (2026-12-22) | FAIR Noncommercial Research License |
| [ActionMeshV2 weights](https://huggingface.co/facebook/ActionMeshV2) | d0f256c | FAIR Noncommercial Research License |
| [DINOv2 ViT-L (video encoder)](https://huggingface.co/facebook/dinov2-large) | 47b73ee | Apache-2.0 |
| [TripoSplat (animated Gaussians only)](https://github.com/VAST-AI-Research/TripoSplat) | d8db9e0 | MIT |
| [TripoSplat-Training (its VAE, animated Gaussians only)](https://github.com/runjie-yan/TripoSplat-Training) | bc94db8 | MIT |
| [gsplat (animated Gaussians only)](https://github.com/nerfstudio-project/gsplat) | 1.5.3 | Apache-2.0 |
| [tensordict](https://github.com/pytorch/tensordict) | 0.7.2 | MIT |
| [fast-simplification](https://github.com/pyvista/fast-simplification) | 0.2.0 | MIT |

| Weights | Source | Licence |
|---|---|---|
| ActionMeshV2: motion model and mesh coupler | [facebook/ActionMeshV2](https://huggingface.co/facebook/ActionMeshV2) | FAIR Noncommercial Research License |
| ActionMeshV2: Gaussian splat coupler (animated splats) (optional) | [facebook/ActionMeshV2](https://huggingface.co/facebook/ActionMeshV2) | FAIR Noncommercial Research License |
| DINOv2 ViT-L, the video encoder | [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large) | Apache-2.0 |
| TripoSG 1.5B weights (makes the model from the first frame) | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) | MIT |
| RMBG-1.4 background remover (videos on a plain background) | [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) | bria-rmbg-1.4 (**non-commercial**) |
| TripoSplat weights with its VAE encoder (animated splats) (optional) | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat) | MIT |

### Audio & video tools

Everything is free and open source. What you make with it is yours.

| Project | Version | Licence |
|---|---|---|
| [FFmpeg (imageio-ffmpeg static build)](https://github.com/imageio/imageio-ffmpeg) | 0.8.2 | BSD-2-Clause (wrapper); FFmpeg binary GPL-3.0 |
| [pyloudnorm](https://github.com/csteinmetz1/pyloudnorm) | 0.2.0 | MIT |
| [python-soundfile (libsndfile)](https://github.com/bastibe/python-soundfile) | 0.14.0 | BSD-3-Clause (libsndfile: LGPL-2.1) |
| [NumPy](https://numpy.org) | 2.3.5 | BSD-3-Clause |
| [SciPy](https://scipy.org) | 1.16.3 | BSD-3-Clause |
| [Pillow (with HarfBuzz/raqm text shaping)](https://python-pillow.github.io) | 12.3.0 | MIT-CMU |
| [Noto Sans fonts (bundled)](https://github.com/notofonts) | 2.x | OFL-1.1 |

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
| [DracoPy (Draco geometry compression)](https://github.com/seung-lab/DracoPy) | 1.5.0 | Apache-2.0 |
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

### Chatterbox voice cloning (Resemble AI)

Free and open, commercial use allowed. Clone only your own voice, or the voice of someone who agreed to it: OpenLift asks for that and records it with every voice, and every file made with a cloned voice carries an inaudible PerTh watermark.

| Project | Version | Licence |
|---|---|---|
| [Chatterbox (Resemble AI)](https://github.com/resemble-ai/chatterbox) | ab55923c (0.1.7) | MIT |
| [Chatterbox weights: Multilingual V3, voice encoder, S3Gen](https://huggingface.co/ResembleAI/chatterbox) | 5bb1f6ee | MIT |
| [PerTh watermarker (Resemble AI)](https://github.com/resemble-ai/Perth) | 1.0.1 | MIT |
| [FFmpeg (imageio-ffmpeg static build)](https://github.com/imageio/imageio-ffmpeg) | 0.8.2 | BSD-2-Clause (wrapper); FFmpeg binary GPL-3.0 |

| Weights | Source | Licence |
|---|---|---|
| Chatterbox Multilingual V3, voice encoder and S3Gen (0.5B) | [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) | MIT |

### Demucs (stem separation)

The code is MIT. The trained weights were described upstream as provided for research purposes and their Hugging Face pages now carry no licence, so their terms are unclear: fine for study and in-house work, check before publishing or selling separated tracks.

| Project | Version | Licence |
|---|---|---|
| [Demucs (Alexandre Défossez, originally Meta AI)](https://github.com/adefossez/demucs) | 4.1.0 | MIT (code) |
| [Hybrid Transformer Demucs weights](https://huggingface.co/adefossez/HTDemucs) | v4 | unclear (see notes) |
| [FFmpeg (imageio-ffmpeg static build)](https://github.com/imageio/imageio-ffmpeg) | 0.8.2 | BSD-2-Clause (wrapper); FFmpeg binary GPL-3.0 |

| Weights | Source | Licence |
|---|---|---|
| HTDemucs (4 stems) | [adefossez/HTDemucs](https://huggingface.co/adefossez/HTDemucs) | unclear |
| HTDemucs fine-tuned (4 stems, cleaner) | [adefossez/HTDemucs-ft](https://huggingface.co/adefossez/HTDemucs-ft) | unclear |
| HTDemucs 6 stems (+ guitar, piano) | [adefossez/HTDemucs-6s](https://huggingface.co/adefossez/HTDemucs-6s) | unclear |

### Image and video studio (Diffusers)

Every model that is downloaded by default allows commercial use. HunyuanVideo 1.5 is optional: its licence does not apply in the EU, the UK and South Korea, and needs an agreement with Tencent above 100 million monthly users.

| Project | Version | Licence |
|---|---|---|
| [Diffusers (Hugging Face)](https://github.com/huggingface/diffusers) | 0.43.0 | Apache-2.0 |
| [FLUX.2 klein 4B (Black Forest Labs)](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | e7b7dc2 | Apache-2.0 |
| [Z-Image-Turbo (Alibaba Tongyi)](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | f332072 | Apache-2.0 |
| [Qwen-Image 2512 and Edit 2511 (Alibaba Qwen), GGUF by Unsloth](https://huggingface.co/Qwen/Qwen-Image-2512) | Q4_K_M | Apache-2.0 |
| [Qwen-Image Lightning LoRAs (LightX2V)](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning) | V1.0, 4 steps | Apache-2.0 |
| [Qwen 360 Diffusion LoRA (ProGamerGov)](https://huggingface.co/ProGamerGov/qwen-360-diffusion) | 2512 v2 | MIT |
| [FastWan 2.2 TI2V 5B (FastVideo)](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers) | 3e18704 | Apache-2.0 |
| [Wan 2.2 TI2V 5B (Alibaba Wan)](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) | b8fff73 | Apache-2.0 |
| [HunyuanVideo 1.5 (Tencent)](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled) | 854c04a | Tencent Hunyuan Community Licence |
| [SeedVR2 (ByteDance), command line by numz and AInVFX](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) | f736211 | Apache-2.0 |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | 0dcc783 | MIT |
| [LaMa (Samsung AI), TorchScript by Sanster](https://github.com/advimman/lama) | big-lama | Apache-2.0 |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | x4plus, x4plus anime 6B, general x4v3 | BSD-3-Clause |
| [Spandrel](https://github.com/chaiNNer-org/spandrel) | 0.4.2 | MIT |
| [Grounding DINO (IDEA Research)](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | tiny | Apache-2.0 |
| [SAM 2.1 (Meta)](https://huggingface.co/facebook/sam2.1-hiera-large) | hiera-large | Apache-2.0 |
| [MoGe-2 (Microsoft)](https://github.com/microsoft/MoGe) | 7ff472d | MIT |
| [NSFW image detection (Falconsai)](https://huggingface.co/Falconsai/nsfw_image_detection) | — | Apache-2.0 |
| [YuNet face detector (bundled)](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | 2023mar | MIT |
| [OmniSVG 1.1 8B (Fudan University, StepFun)](https://github.com/OmniSVG/OmniSVG) | 308b49b | Apache-2.0 |

| Weights | Source | Licence |
|---|---|---|
| Safety check for pictures | [Falconsai/nsfw_image_detection](https://huggingface.co/Falconsai/nsfw_image_detection) | Apache-2.0 |
| FLUX.2 klein 4B: makes, edits and fills pictures (optional) | [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Apache-2.0 |
| Z-Image Turbo: the most natural photographs (optional) | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Apache-2.0 |
| Qwen-Image: text encoder and decoder (optional) | [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) | Apache-2.0 |
| Qwen-Image 2512 (4-bit): best with writing in the picture (optional) | [unsloth/Qwen-Image-2512-GGUF](https://huggingface.co/unsloth/Qwen-Image-2512-GGUF) | Apache-2.0 |
| Qwen-Image 2512 Lightning (4 steps) (optional) | [lightx2v/Qwen-Image-2512-Lightning](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning) | Apache-2.0 |
| Qwen-Image-Edit 2511 (4-bit): the most exact edits (optional) | [unsloth/Qwen-Image-Edit-2511-GGUF](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF) | Apache-2.0 |
| Qwen-Image-Edit settings (optional) | [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Apache-2.0 |
| Qwen-Image-Edit 2511 Lightning (4 steps) (optional) | [lightx2v/Qwen-Image-Edit-2511-Lightning](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) | Apache-2.0 |
| 360° pictures (LoRA for Qwen-Image) (optional) | [ProGamerGov/qwen-360-diffusion](https://huggingface.co/ProGamerGov/qwen-360-diffusion) | MIT |
| FastWan 2.2 5B: 720p video in 3 steps (optional) | [FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers) | Apache-2.0 |
| Wan 2.2 5B: slower, more careful movement (optional) | [Wan-AI/Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) | Apache-2.0 |
| HunyuanVideo 1.5, 480p, from a picture (optional) | [hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled) | Tencent Hunyuan Community Licence (not for the EU, the UK and South Korea) |
| SeedVR2 3B: sharpens and enlarges video (optional) | [numz/SeedVR2_comfyUI](https://huggingface.co/numz/SeedVR2_comfyUI) | Apache-2.0 |
| LaMa: removes things from pictures (optional) | [github.com](https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt) | Apache-2.0 |
| BiRefNet: cuts objects out (optional) | [github.com](https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-general-epoch_244.pth) | MIT |
| Real-ESRGAN: enlarges photos (optional) | [github.com](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth) | BSD-3-Clause |
| Real-ESRGAN: enlarges drawings (optional) | [github.com](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth) | BSD-3-Clause |
| Real-ESRGAN: enlarges video quickly (optional) | [github.com](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth) | BSD-3-Clause |
| Grounding DINO: finds things by name (optional) | [IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | Apache-2.0 |
| SAM 2.1: exact outlines (optional) | [facebook/sam2.1-hiera-large](https://huggingface.co/facebook/sam2.1-hiera-large) | Apache-2.0 |
| MoGe-2: depth for 360° pictures (optional) | [Ruicheng/moge-2-vitl](https://huggingface.co/Ruicheng/moge-2-vitl) | MIT |
| OmniSVG 1.1 8B: redraws pictures as clean vectors (optional) | [OmniSVG/OmniSVG1.1_8B](https://huggingface.co/OmniSVG/OmniSVG1.1_8B) | Apache-2.0 |
| Qwen2.5-VL 7B: settings and words only (for OmniSVG) (optional) | [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | Apache-2.0 |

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

### Image → clean shape (Hunyuan3D 2.1)

Not licensed for use in the EU, the UK and South Korea. Elsewhere commercial use is allowed; above one million monthly users an agreement with Tencent is needed. PartCrafter and TripoSplat (both MIT) are the open alternatives.

| Project | Version | Licence |
|---|---|---|
| [Hunyuan3D 2.1 (Tencent)](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) | 82920d6 | Tencent Hunyuan 3D 2.1 Community License |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | 0dcc783 | MIT |

| Weights | Source | Licence |
|---|---|---|
| Hunyuan3D 2.1 shape model | [tencent/Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) | Tencent Hunyuan 3D 2.1 Community License (not for the EU, the UK and South Korea) |
| BiRefNet: cuts objects out | [github.com](https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-general-epoch_244.pth) | MIT |

### IndicF5 voice cloning (AI4Bharat)

The weights are gated: accept AI4Bharat's conditions on Hugging Face and add your token in Settings. Clone only your own voice, or the voice of someone who agreed to it: OpenLift asks for that and records it with every voice, and every file made with a cloned voice carries an inaudible PerTh watermark.

| Project | Version | Licence |
|---|---|---|
| [IndicF5 (AI4Bharat)](https://github.com/AI4Bharat/IndicF5) | 13f7c4d6 | No licence file in the code repository (a fork of F5-TTS, MIT) |
| [IndicF5 weights](https://huggingface.co/ai4bharat/IndicF5) | main | MIT |
| [Vocos vocoder (charactr)](https://huggingface.co/charactr/vocos-mel-24khz) | 0feb3fdd | MIT |
| [F5-TTS](https://github.com/SWivid/F5-TTS) | (fork base) | MIT |
| [PerTh watermarker (Resemble AI)](https://github.com/resemble-ai/Perth) | 1.0.1 | MIT |
| [FFmpeg (imageio-ffmpeg static build)](https://github.com/imageio/imageio-ffmpeg) | 0.8.2 | BSD-2-Clause (wrapper); FFmpeg binary GPL-3.0 |

| Weights | Source | Licence |
|---|---|---|
| IndicF5 (0.4B, 11 Indian languages) (gated: accept on Hugging Face) | [ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5) | MIT |
| Vocos vocoder (24 kHz mel), used by IndicF5 | [charactr/vocos-mel-24khz](https://huggingface.co/charactr/vocos-mel-24khz) | MIT |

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

### Text → body motion (NVIDIA Kimodo)

Commercial use is allowed. Built with Meta Llama 3: its licence asks for that notice where you hand on the model itself, not the motions you make.

| Project | Version | Licence |
|---|---|---|
| [Kimodo (NVIDIA)](https://github.com/nv-tlabs/kimodo) | e1c219c | Apache-2.0 |
| [Kimodo-SOMA-RP v1.2 weights](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) | 0e3c890 | NVIDIA Open Model License |
| [LLM2Vec text encoder (McGill NLP)](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised) | — | MIT (adapters); Meta Llama 3 Community License (base model) |
| [Eigen (compiled in)](https://gitlab.com/libeigen/eigen) | 3.4.0 | MPL-2.0 |
| [pybind11 (compiled in)](https://github.com/pybind/pybind11) | 2.11.1 | BSD-3-Clause |

| Weights | Source | Licence |
|---|---|---|
| Kimodo SOMA RP v1.2 | [nvidia/Kimodo-SOMA-RP-v1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) | NVIDIA Open Model License |
| LLM2Vec adapter 1 of 2 | [McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp) | MIT |
| LLM2Vec adapter 2 of 2 | [McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised) | MIT |
| Meta Llama 3 8B Instruct (text encoder) (gated: accept on Hugging Face) | [meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) | Meta Llama 3 Community License |

### Kokoro TTS

Free and open: the voices may be used for any purpose, including commercial work.

| Project | Version | Licence |
|---|---|---|
| [Kokoro-82M (hexgrad)](https://huggingface.co/hexgrad/Kokoro-82M) | 1.0 | Apache-2.0 |
| [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) | 0.6.1 | MIT |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | 1.32.0 | MIT |
| [eSpeak NG (espeakng-loader)](https://github.com/espeak-ng/espeak-ng) | 0.2.4 | GPL-3.0 |
| [phonemizer](https://github.com/bootphon/phonemizer) | 3.6.0 | GPL-3.0 |
| [FFmpeg (imageio-ffmpeg static build)](https://github.com/imageio/imageio-ffmpeg) | 0.8.2 | BSD-2-Clause (wrapper); FFmpeg binary GPL-3.0 |

| Weights | Source | Licence |
|---|---|---|
| Kokoro v1.0 voice model (ONNX) | [github.com](https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx) | Apache-2.0 |
| Kokoro v1.0 voices (54) | [github.com](https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin) | Apache-2.0 |

### LichtFeld Studio (optional external engine) (external program you install yourself)

| Project | Version | Licence |
|---|---|---|
| [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) | tested against fce11b2 (2026-12-02) | GPL-3.0 |

### Local language model (llama.cpp)

| Project | Version | Licence |
|---|---|---|
| [llama.cpp, via llama-cpp-python](https://github.com/abetlen/llama-cpp-python) | 0.3.38 | MIT |
| [Gemma 4 12B Instruct QAT (Google), GGUF by Unsloth](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF) | UD-Q4_K_XL | Apache-2.0 |
| [Qwen3.6 35B-A3B (Alibaba Qwen), GGUF by Unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | UD-Q4_K_XL | Apache-2.0 |
| [Qwen2.5-Coder Instruct GGUF (Alibaba Qwen)](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF) | Q4_K_M | Apache-2.0 |

| Weights | Source | Licence |
|---|---|---|
| Gemma 4 12B Instruct (QAT Q4) (optional) | [unsloth/gemma-4-12B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF) | Apache-2.0 |
| Qwen3.6 35B-A3B (Q4) (optional) | [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | Apache-2.0 |
| Qwen2.5-Coder 14B Instruct (Q4_K_M) (optional) | [Qwen/Qwen2.5-Coder-14B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct-GGUF) | Apache-2.0 |
| Qwen2.5-Coder 7B Instruct (Q4_K_M) (optional) | [Qwen/Qwen2.5-Coder-7B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF) | Apache-2.0 |

### MMAudio (sound effects) — **non-commercial parts**

Non-commercial: MMAudio's weights are CC BY-NC 4.0 and its CLIP encoder is under Apple's research licence. Fine for museum exhibits, education and research; not for sale or paid client work.

| Project | Version | Licence |
|---|---|---|
| [MMAudio (Ho Kei Cheng et al., CVPR 2025)](https://github.com/hkchengrex/MMAudio) | 974010a | MIT (code); CC BY-NC 4.0 (weights) |
| [DFN5B CLIP ViT-H/14 (Apple)](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-384) | main | Apple AMLR (research) |
| [BigVGAN v2 (NVIDIA)](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x) | main | MIT |
| [Synchformer (Iashin et al.)](https://github.com/v-iashin/Synchformer) | MMAudio v0.1 release | MIT |
| [FFmpeg (imageio-ffmpeg static build)](https://github.com/imageio/imageio-ffmpeg) | 0.8.2 | BSD-2-Clause (wrapper); FFmpeg binary GPL-3.0 |

| Weights | Source | Licence |
|---|---|---|
| MMAudio large 44.1 kHz v2 | [hkchengrex/MMAudio](https://huggingface.co/hkchengrex/MMAudio) | CC-BY-NC-4.0 (**non-commercial**) |
| MMAudio audio autoencoder (44.1 kHz) | [github.com](https://github.com/hkchengrex/MMAudio/releases/download/v0.1/v1-44.pth) | CC-BY-NC-4.0 (**non-commercial**) |
| Synchformer (keeps sound in time with the picture) | [github.com](https://github.com/hkchengrex/MMAudio/releases/download/v0.1/synchformer_state_dict.pth) | MIT |
| DFN5B CLIP ViT-H/14 384 (Apple) | [apple/DFN5B-CLIP-ViT-H-14-384](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-384) | Apple AMLR (research) |
| BigVGAN v2 vocoder 44 kHz (NVIDIA) | [nvidia/bigvgan_v2_44khz_128band_512x](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x) | MIT |

### Indic Parler-TTS (AI4Bharat)

Free and open, commercial use allowed. The weights are gated: accept AI4Bharat's terms on Hugging Face and add your token in Settings.

| Project | Version | Licence |
|---|---|---|
| [Indic Parler-TTS (AI4Bharat)](https://huggingface.co/ai4bharat/indic-parler-tts) | main | Apache-2.0 |
| [Parler-TTS (Hugging Face)](https://github.com/huggingface/parler-tts) | 0.2.3 | Apache-2.0 |
| [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec) | 1.0.0 | MIT |
| [Flan-T5 large tokenizer (Google)](https://huggingface.co/google/flan-t5-large) | main | Apache-2.0 |
| [FFmpeg (imageio-ffmpeg static build)](https://github.com/imageio/imageio-ffmpeg) | 0.8.2 | BSD-2-Clause (wrapper); FFmpeg binary GPL-3.0 |

| Weights | Source | Licence |
|---|---|---|
| Indic Parler-TTS (0.9B) (gated: accept on Hugging Face) | [ai4bharat/indic-parler-tts](https://huggingface.co/ai4bharat/indic-parler-tts) | Apache-2.0 |
| Voice-description tokenizer (Flan-T5) | [google/flan-t5-large](https://huggingface.co/google/flan-t5-large) | Apache-2.0 |

### Image → model in parts (PartCrafter)

| Project | Version | Licence |
|---|---|---|
| [PartCrafter (Peking University, ByteDance)](https://github.com/wgsxm/PartCrafter) | 3d773bf | MIT |
| [PartCrafter weights](https://huggingface.co/wgsxm/PartCrafter) | — | MIT |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | 0dcc783 | MIT |

| Weights | Source | Licence |
|---|---|---|
| PartCrafter weights | [wgsxm/PartCrafter](https://huggingface.co/wgsxm/PartCrafter) | MIT |
| BiRefNet: cuts objects out | [github.com](https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-general-epoch_244.pth) | MIT |

### Image → 3D, true to the picture (Pixal3D, on TRELLIS.2) — **non-commercial parts**

Textures are baked with nvdiffrast, as in TRELLIS.2: NVIDIA's Source Code License allows non-commercial use only; ask NVIDIA for a commercial licence. The DINOv3 image encoder is gated on Hugging Face and shared with TRELLIS.2.

| Project | Version | Licence |
|---|---|---|
| [Pixal3D (Tencent ARC)](https://github.com/TencentARC/Pixal3D) | f7cf384 | MIT |
| [Pixal3D weights](https://huggingface.co/TencentARC/Pixal3D) | b0cb2e1 | MIT |
| [NAF feature upsampler (valeo.ai)](https://github.com/valeoai/NAF) | 37f2dfc | Apache-2.0 |
| [MoGe-2 (Microsoft)](https://github.com/microsoft/MoGe) | 7ff472d | MIT |
| [utils3d for MoGe](https://github.com/EasternJournalist/utils3d-moge) | 62f09d5 | MIT |
| [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | — | MIT |
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | 253ac4f | NVIDIA Source Code License |

| Weights | Source | Licence |
|---|---|---|
| Pixal3D weights | [TencentARC/Pixal3D](https://huggingface.co/TencentARC/Pixal3D) | MIT |
| Pixal3D multi-view (2–4 pictures of one object) (optional) | [TencentARC/Pixal3D](https://huggingface.co/TencentARC/Pixal3D) | MIT |
| NAF upsampler | [github.com](https://github.com/valeoai/NAF/releases/download/model/naf_release.pth) | Apache-2.0 |
| MoGe-2 (camera of the photo) | [Ruicheng/moge-2-vitl](https://huggingface.co/Ruicheng/moge-2-vitl) | MIT |
| DINOv3 ViT-L/16 image encoder (gated, shared with TRELLIS.2) | [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | DINOv3 License |
| BiRefNet background remover (shared with TRELLIS.2) | [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | MIT |

### Body tracking from video (MediaPipe)

| Project | Version | Licence |
|---|---|---|
| [MediaPipe (Google), with its pose models](https://github.com/google-ai-edge/mediapipe) | 0.10.21 | Apache-2.0 |
| [OpenCV](https://github.com/opencv/opencv-python) | 4.11.0.86 | Apache-2.0 |

### Background masking (AI, ISNet)

| Project | Version | Licence |
|---|---|---|
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | 1.32.0 | MIT |
| [OpenCV (headless)](https://github.com/opencv/opencv-python) | 5.1.0.95 | Apache-2.0 |
| [DIS / ISNet (model architecture and weights)](https://github.com/xuebinqin/DIS) | isnet-general-use | Apache-2.0 |

| Weights | Source | Licence |
|---|---|---|
| ISNet general-use (salient object) | [github.com](https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx) | Apache-2.0 |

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

Two parts allow non-commercial use only: diso (CC BY-NC 4.0), with which TripoSG turns every result into a mesh, and BRIA RMBG-1.4, which removes the background as in TripoSG's own scripts. For commercial work use Image → model in parts or Image → Gaussian splat; both are MIT.

| Project | Version | Licence |
|---|---|---|
| [TripoSG (VAST / Tripo)](https://github.com/VAST-AI-Research/TripoSG) | fc5c409 (2025-04-18) | MIT |
| [diso (iso-surface extraction)](https://github.com/SarahWeiii/diso) | 0.1.4 | CC BY-NC 4.0 (non-commercial) |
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
| OPT-350M layout file (config.json only, no weights) | [facebook/opt-350m](https://huggingface.co/facebook/opt-350m) | OPT-175B licence (only the config file is used) |

### Vector tracing (VTracer)

| Project | Version | Licence |
|---|---|---|
| [VTracer (visioncortex)](https://github.com/visioncortex/vtracer) | 1.0.0 | MIT OR Apache-2.0 |

### Whisper (faster-whisper)

Free and open, commercial use allowed.

| Project | Version | Licence |
|---|---|---|
| [faster-whisper (SYSTRAN)](https://github.com/SYSTRAN/faster-whisper) | 1.2.1 | MIT |
| [CTranslate2 (OpenNMT)](https://github.com/OpenNMT/CTranslate2) | 4.9.4 | MIT |
| [Whisper large-v3 / turbo / small (OpenAI, CTranslate2 conversions)](https://github.com/openai/whisper) | large-v3 | MIT |
| [NVIDIA cuBLAS and cuDNN runtime](https://developer.nvidia.com/cudnn) | 12 / 9 | NVIDIA proprietary (redistributable) |

| Weights | Source | Licence |
|---|---|---|
| Whisper large-v3 turbo (fast) | [mobiuslabsgmbh/faster-whisper-large-v3-turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) | MIT |
| Whisper large-v3 (most accurate; translation) | [Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | MIT |
| Whisper small (light, for the CPU) | [Systran/faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small) | MIT |
