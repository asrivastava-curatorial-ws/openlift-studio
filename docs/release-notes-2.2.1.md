OpenLift Studio 2.2.1 fixes every failure and skip from the first GPU run of the 2.2 audio suite
(RTX A4000, Kubuntu 24.04). Updating from 2.2.0 keeps every installed engine and weight.

## Downloads

| File | For |
|---|---|
| `OpenLift.Studio_2.2.1_amd64.deb` | Debian, Ubuntu, Kubuntu: `sudo apt install ./OpenLift.Studio_2.2.1_amd64.deb` |
| `OpenLift.Studio-2.2.1-1.x86_64.rpm` | Fedora, openSUSE |
| `OpenLift.Studio_2.2.1_amd64.AppImage` | any x86_64 Linux: `chmod +x` it and run it |
| `openlift-studio-2.2.1-src.tar.gz` | source |

## Fixed

| Symptom in 2.2.0 | Cause | 2.2.1 |
|---|---|---|
| Text → CAD / Text → SVG: installing llama.cpp for the GPU failed with "'_Float32' does not name a type" | An active **conda environment** leaked its `nvcc`, compilers, `CUDA_HOME` and flags into the build | Installs, downloads and jobs ignore conda/venv activation and compiler overrides from the shell. Only system CUDA toolkits are used, CMake is pinned to the chosen toolkit, and a quick nvcc check runs before the long compile (with a fallback to a supported `g++-N`) |
| Speech → Subtitles: "open() got an unexpected keyword argument 'metadata_errors'" | PyAV 19 (12 Dec) dropped an argument faster-whisper 1.2.1 uses | PyAV 18.1.1 is pinned and reaches installed engines in seconds, with no reinstall. Errors are reported per file |
| Songs → House style stopped at once: "the following arguments are required: --dataset-dir, --output-dir" | ACE-Step's trainer needs both paths even when it only reads the songs | Both are passed; a test now checks the command lines against ACE-Step's real argument parser |
| Indic Parler-TTS: its tokenizer was not downloaded after the gated model failed | Gated weights were fetched first | Weights that are not gated are fetched first; the message links the licence page |
| Smoke test: Parler cases ran after a failed download; splat finishing was skipped | `ensure` only checked the environment; only the `mask` case made a splat | A failed weight download is a failed install; a gated model is a SKIP with the steps; splat finishing uses the masked splat |

## Before the next GPU run

**Indic Parler-TTS (narration in 21 languages) is gated.** Open
<https://huggingface.co/ai4bharat/indic-parler-tts>, accept AI4Bharat's terms with your Hugging Face
account, create a **read** token at <https://huggingface.co/settings/tokens>, and save it in
**Settings → Hugging Face token** (or `export HF_TOKEN=hf_…` for the smoke test).

Re-run only what failed or was skipped:

```bash
scripts/gpu_smoke_test.sh mask exhibit textcad svg tts subtitles style
```

A conda environment can stay active; OpenLift now ignores it.

Full list of changes: [CHANGELOG.md](../CHANGELOG.md).
