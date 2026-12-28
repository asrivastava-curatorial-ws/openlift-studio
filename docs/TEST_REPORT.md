# Test report — OpenLift Studio

## 2.7.2 (2026-12-25): animated 3D models from video (ActionMeshV2)

Tested on the same PC without a GPU. **Not run:** ActionMeshV2's real weights (12 GB, GPU only), generating the model
from the first frame (its TripoSG surface extraction, `diso`, builds only with CUDA), and animated splats with the real
library (gsplat builds only with CUDA). Nobody has judged an animation made by the full model yet:
`scripts/gpu_smoke_test.sh animate4d animate4dgs` is the first real run.

### ActionMeshV2's own code, with tiny stand-in weights on the CPU

Its pinned source, unmodified, with a motion model, decoupler, coupler, DINOv2 and TripoSG VAE of a few kilobytes built
from its own classes (`tests/diffusion/make_tiny_actionmesh.py`):

- your own mesh animated by a folder of cut-out frames: a skinned GLB with one key per frame at 24 fps;
- a video on white (a stand-in for RMBG-1.4) with a GLB as OpenLift's texturing writes it (WebP texture, a turned node),
  from 0.2 s for 1.2 s at 24 fps: 29 morph targets, the texture kept as PNG;
- an STL made by an earlier step, frames from an earlier cut-out step at their own rate;
- what it cannot use: 9 frames, a Draco GLB, an FBX, a splat given as a mesh, a Z-up splat: each with its reason.

Animated splats ran with a stand-in of the library: OpenLift's −Y-up splat reaches it Y-up and its frames come back −Y-up
(positions, rotations and the colour in 64 directions from 3DGS's own `eval_sh`, degree 3, agree to 10⁻⁴).

SAM 2.1's video model (transformers' streaming `Sam2VideoModel`, tiny weights) followed a subject through a clip and the
step wrote every frame, a WebM that keeps its transparency (`yuva420p`), the subject on green and the mask.

### Suites

| Suite | Result |
|---|---|
| Worker tests as in CI | 352 passed, 52 skipped; the 5 storage-move tests that need 2 GB free disk ran out of it mid-suite and passed on their own (12/12) |
| Worker tests with local tool environments | 373 passed, plus the same storage tests |
| Real libraries, tiny models (`test_studio.py`) | 23 passed, 1 skipped (BiRefNet weights not set) |
| `test_animated_3d.py` (ActionMeshV2's own code) | 15 passed |
| Contract tests | ActionMeshV2's API, stage messages and progress bar as our adapter follows them; its submodules are OpenLift's TripoSG and TripoSplat pins |
| `check_manifests.py` | all engines resolve |
| Browser: 2.7 parts · whole app · audio · voices · jobs | 36/36 · 39/39 · 25/25 · 13/13 · 10/10 |
| Browser: packaged exhibits, with an ActionMeshV2 GLB that plays in a loop | 25/25 |
| Viewer: models animated by ActionMeshV2's own GLB writer (skin of 1,024 joints; 48 morph targets) | both play |
| Installed `.deb` in the desktop webview (WebKitGTK) | 29/29 |
| Package against the source | adapters, worker and notices identical |

## 2.7.1 (2026-12-23): several pictures, live smoke-test progress

Tested on the same PC without a GPU. Not run: Pixal3D's multi-view weights, and Gemma 4 or Qwen3.6 looking at real
reference pictures. The orbit cameras were checked against Pixal3D's own example to 1e-15; the framing on its four
example views (each the same height, as wide as they are).

| Suite | Result |
|---|---|
| Worker tests as in CI | 335 passed; the 9 storage-move tests need 2 GB free disk and passed (12/12) once it was freed |
| Worker tests with local tool environments | 357 passed, plus the same storage tests |
| Real libraries, tiny models | 20 passed, incl. one object cut out of two pictures with the real BiRefNet |
| Contract tests | Pixal3D's multi-view pipeline, extractor and loader as our adapter uses them |
| `check_manifests.py` | all engines resolve |
| Browser: 2.7 parts · whole app · audio · voices · jobs | 31/31 · 39/39 · 25/25 · 13/13 · 10/10 |
| Stand-in llama.cpp with Gemma's vocabulary size | the long instructions are read once; then 7 tokens per new request |

## 2.7.0 (2026-12-22): pictures, video, animation, more 3D

Tested on a PC without a GPU (2 CPU cores, 8 GB RAM, no access to Hugging Face).

### Not run: please read first

- **No full model of the new engines was run:** FLUX.2 klein, Z-Image, Qwen-Image, Wan 2.2, HunyuanVideo, SeedVR2,
  Grounding DINO, SAM 2.1, MoGe-2, OmniSVG, Kimodo, Pixal3D, Hunyuan3D, PartCrafter, Gemma 4, Qwen3.6, ACE-Step XL SFT
  and its 4B planner. Whether songs, parts, pictures, clips and shapes are *good* can only be judged on a GPU PC.
- **The exact file lists** of some weights were taken from the projects' code and pages, not from a finished
  download. If one is wrong, that download or first start says which file is missing.
- **VR on a headset** was not tried for the new "stand inside" scenes; looking around in a browser was.
- **Windows** was checked by resolving every package for it, not by running.
- `scripts/gpu_smoke_test.sh textcad svg song improve image video film motion more3d` is the first real run.

### Run with real weights

- **LaMa** on a 2832 × 1600 photo: a car, a van, a man, two bollards and a bin taken out in 8 s on the CPU; no pixel
  further than 4 px from the marks changed. A spoon taken off a saucer: docs/screenshots/before-after.jpg.
- **Real-ESRGAN** (photo, drawing, video models), **BiRefNet** and **ISNet** on photos; the results were looked at.
- **YuNet** face check, **MediaPipe** body tracking, **NAF** (the replacement of its compiled part differs by at most
  7 × 10⁻⁷), **Kokoro** and **Demucs**.

### Run with the real libraries and tiny random models

`test_studio.py`, 18 tests: Diffusers, Transformers, GGUF loading, LoRA fusing, memory offloading, TripoSG's,
PartCrafter's and Hunyuan3D's own pipelines, MoGe's and OmniSVG's own code. Every tool of Image Studio, both video
tools, the place tool and the redraw tool wrote complete, valid files.

### Suites

| Suite | Result |
|---|---|
| Worker tests as in CI | 334 passed, 37 skipped (they need local tool environments) |
| Worker tests with local tool environments | 353 passed, 3 skipped (integration environments not configured) |
| Real libraries, tiny models | 18 passed |
| Contract tests against the pinned sources | 19 passed |
| `check_manifests.py`, every engine, Linux and Windows | all resolve |
| Browser: 2.7 parts · whole app · exhibits · packaged exhibit | 28/28 · 39/39 · 21/21 · 21/21 |
| Browser: audio · voices · jobs · storage move · foreign files | 25/25 · 13/13 · 10/10 · 11/11 · 16/16 |
| Installed `.deb` in the desktop webview (WebKitGTK), over 2.3.2's data | 29/29; new: motion, before and after, a place from the inside, painting a part |
| Installed `.deb`, first start with an empty data folder | 8/8, ready in 12 s |
| `.deb` against the source: adapters, worker, runtime list, notices | identical |
| CI's test job on the source archive, in a fresh environment from the lock files | worker tests 334 passed, contract tests 19 passed, interface type-checked and built |
| Every pinned commit (25) and every direct download (6) at its publisher | all still available |

### Measured

- **Motion:** limbs point the same way after retargeting (0.00° error) between skeletons with other proportions and
  rest poses.
- **360° distances** on a computed room: median error 0.8 %, 98 % within 1.7 %; no holes 0.3 to 0.5 m from the centre.
- **OmniSVG paths** against upstream's own drawing library: 752 of 752 identical.
- **Smoke test:** each of its 69 runs was compared with the tools' real inputs, options and downloads.

### Found by these tests and fixed before release

- Small things taken out of large photos left a faint outline: the last step blended with a mask blurred in
  proportion to the photo. Each part is now filled in its own window, and the old picture cannot show through.
- Hunyuan3D and PartCrafter could not have been installed: the newest kornia needs Python 3.11, their environment has
  3.10. Pinned at 0.8.2.
- Text → Image could not be started with its default settings: the browser sends "1", the option was "1.0".
- The improver switched itself on for songs and parts once a language model was installed. It is off until ticked now.
- A shared module switched Hugging Face to offline when it was imported; in one process with the download code, later
  downloads were refused.
- Deleting or moving a storyboard's shot attached its pictures to the wrong shots.

## 2.3.2 (2026-12-22)

- **2.3.1 GPU run.**
  - Passed: IndicF5 installed (the pyarrow pin held); Clone a voice (4 s); Chatterbox English (20 s) and
    Hindi (19 s); the voice changer (15 s).
  - Failed: IndicF5's first narration, while loading its model: `LocalEntryNotFoundError` from
    `hf_hub_download`.
- **Cause, from IndicF5's model code (a public mirror of the gated repository).** It calls
  `hf_hub_download(config.name_or_path, …)` for its weights and vocabulary, and loads Vocos by repo id.
- **Tests** (`test_voices.py`, 16 tests):
  - The stand-in makes those calls against the real huggingface_hub offline; without the fix they raise.
  - The adapter answers them from the downloaded snapshots.
  - A missing vocoder is named.
  - Files that are not on disk still fail offline.
- **Related suites:** narration, audio pipelines, environments, manifests, server and hardware tests,
  65 passed.
- **Full worker suite:** 208 passed, 4 skipped.
- **Manifests:** `check_manifests.py --only indicf5` resolves on Linux and Windows.
- **Packages:** the `.deb` matches the source, adapters and worker included. Its third-party notices
  now list Vocos.
- **Desktop:** the installed `.deb` passed the desktop-app test, 25/25.
- **GPU run (RTX A4000, Kubuntu 24.04), `voices` case:** all seven passed, including IndicF5 Kannada
  narration (35 s), Chatterbox English (22 s) and Hindi (20 s), and the voice changer (17 s).
- **CI's test job, run here on the files committed for v2.3.2** (fresh environment from the lock, no local
  test settings): worker tests 186 passed, 23 skipped; contract tests 10 passed.

## 2.3.1 (2026-12-22)

From the 2.3.0 GPU run (RTX A4000):
- **Passed:** Text → CAD (7 s), Kokoro (English, Hindi), Clone a voice (3 s); narration in the cloned voice
  with Chatterbox V3, English (58 s, first load included) and Hindi lively (21 s); the voice changer on a
  video with the background kept (18 s).
- **Failed:** IndicF5's install verification, "pyarrow requires NumPy 2.0 or newer, found 1.26.4".

Reproduced and fixed here:
- **Import test.** IndicF5's resolved compiled packages were installed beside numpy 1.26.4 (Python 3.11)
  and each was imported. Only pyarrow 27.0.0 failed.
- **Bisection.** pyarrow 21–25 import and build a table; 26.0.0 raises the same error. pyarrow is now
  pinned at 25.0.0.
- **Re-check.** `check_manifests`: IndicF5 resolves on Linux (138 packages) and Windows (126), and passes
  the new runtime guard.
- **Guard tests** (`test_manifest_runtime.py`, 2 tests): the pin rule over every manifest, and the
  checker's verdicts.
- **All engines.** `check_manifests` over all of them: every environment resolves and passes the runtime guard.
- **Desktop.** The installed 2.3.1 `.deb` passed the desktop-app test, 25/25.

## 2.3.0 (2026-12-22): My voices

The engines are new and untested on a GPU: the stand-ins mirror the pinned upstream APIs, read from the source
at Chatterbox commit ab55923c, IndicF5 commit 13f7c4d6, resemble-perth 1.0.1 and faster-whisper 1.2.1.

- **Dependencies.**
  - `check_manifests`: Chatterbox resolves 107 packages on Linux and 94 on Windows; IndicF5 138 and
    126.
  - Chatterbox's pins (diffusers 0.29.0 with huggingface-hub 1.33): every hub name that diffusers
    imports was imported in a scratch venv.
  - IndicF5's `x_transformers` imports exist in the pinned 2.3.12.
- **Adapters** (`test_voices.py`, 14 tests).
  - *Clone a voice:* cuts 6–15 s between words (24 kHz mono), with its transcript, the consent record
    and the detected language. It refuses without consent, without a speaker's name for "permission",
    for a clip under 4 s, and for unreadable sound.
  - *Narration in a cloned voice:*
    - Chatterbox loads V3 from the local weights, prepares the voice once, maps delivery to
      exaggeration and CFG weight, and watermarks every line; `.voice.json` holds the provenance.
    - IndicF5 gets the reference and its transcript on every line.
    - A missing or path-like voice id is refused.
  - *Voice changer:*
    - 45 s is converted in pieces of 20 s or less, cut at quiet points, and keeps its exact length.
      With the background kept, the result is 24 kHz.
    - A real H.264/AAC video gets its new sound with the picture copied.
    - Missing stems give a warning.
  - *Pipelines:* engine choice by language, consent validation, steps; API list, rename (consent
    fields fixed), delete, path guard; voices included in a storage move.
- **Browser** (`tests/ui/voices_ui.py`, 13/13, real worker and Chrome): the voice picker appears only
  for "My voice". The male/female choice hides, the card plays the reference and shows the speaker and
  consent, and the voice changer offers the same voices. Deleting removes the folder, and the empty
  state opens Clone a voice. Its consent choice comes first, and the speaker's name appears only for
  "permission".
- **Suites:** worker 204 passed, 4 skipped. ui_smoke 38/38 (29 tools); jobs cleanup UI 10/10. The
  installed 2.3.0 `.deb` passed the desktop-app test, 25/25.

## 2.2.3 (2026-12-22)

- **Text → CAD.** Reproduced with real CadQuery 2.5.2:
  - The strict build of `.workplane(centered=True)` fails at line 13, the line of the call, naming the
    method's parameters.
  - The lenient build drops the argument and produces the intended plate; its volume matches the correct
    program, 49,215.784 mm³.
  - The adapter test runs the whole flow: the signature and hint go in the fix request, then the part is
    delivered with a warning, the `left_out` metric and the line noted in `part.py`. Text → CAD:
    6 passed (the 7th, real llama.cpp, needs the GPU env).
- **Jobs → Clean up** (`test_job_cleanup.py`, 4 tests):
  - Default statuses with a preview that deletes nothing.
  - Ages, with House style jobs kept and running jobs untouched.
  - Symbolic links are not followed: the linked song survives.
  - The API endpoint, including its token check.
- **Browser test** (`tests/ui/jobs_cleanup_ui.py`, 10/10, real worker and Chrome):
  - The Failed (2) filter.
  - The menu's four choices.
  - The question shows the count and size.
  - The jobs and folders are gone afterwards.
  - The House style is kept with its folder.
  - "Nothing to clean up" is said without a question.
  - No page errors.
- **Suites:** worker 190 passed, 4 skipped (the same four as before). The installed 2.2.3 `.deb` passed the desktop-app test, 25/25.

## 2.2.2 (2026-12-22)

The 2.2.1 GPU smoke test (RTX A4000, conda env active) passed 12 of 14 cases. That included llama.cpp
compiled for the GPU, Indic Parler-TTS, Whisper turbo and large-v3, and splat finishing. The two failures:

- **House style:** reproduced with the stand-in trainer, which now asks "Start training? [Y/n]" and
  aborts on empty input like ACE-Step's real one. Both trainer command lines parse with ACE-Step's
  vendored parser and carry `--yes` and `--plain`. That check rejected the first fix, which put them after
  `fixed`. Exit-0 `[FAIL]` reports, "0 steps" and out of memory, now fail the job with the trainer's words.
  The house-style tests pass, 9 of 9.
- **Text → CAD:** reproduced with real CadQuery 2.5.2 ("Chamfer requires that edges be selected",
  line 21). The `.edges("|Z").chamfer(2)` idiom and the new worked example build. Lenient checker builds:
  - The smoke-test plate is built without the chamfer, so the volume matches the plate minus its holes.
  - An oversized 6 mm top fillet on a 4 mm plate is left out, while its 3 mm corner fillets stay.
  The adapter test runs the whole flow: a hint in the fix request, then delivery with a warning and the
  line noted in `part.py`.
- **Suites:** worker 185 passed, 4 skipped (the same four skips as before: no GPU, no Hugging Face). The
  installed 2.2.2 `.deb` passed the desktop-app test, 25/25.

## 2.2.1 (2026-12-21): fixes from the first GPU run of the audio suite

The fixes come from the 2.2.0 GPU smoke-test log (RTX A4000 16 GB, Kubuntu 24.04, driver 580). They
were tested in the CPU sandbox, which runs the same Ubuntu 24.04, GCC 13.3, glibc 2.39 and CMake 3.28.

- **Shell environment** (`test_shell_env.py`, 8 tests):
  - A conda shell, with its env and base on `PATH` and its `CC`/`CXX`, flags, `NVCC_PREPEND_FLAGS`,
    `CMAKE_ARGS` and `CUDA_HOME`, reaches neither builds nor jobs. System folders and a system
    `CUDA_HOME` are kept, and a distro-packaged conda in `/usr/bin` never removes `/usr/bin`.
  - Toolkit discovery skips a newer `nvcc` inside a conda env and picks the system 12.6; a toolkit set in
    Settings is still used.
  - CUDA build steps get `CUDACXX`, `CUDAToolkit_ROOT` and the checked host compiler.
  - The nvcc check, with scripted `nvcc`s:
    - falls back from the default compiler to a working `g++-N`;
    - keeps the default compiler when it works;
    - otherwise stops with nvcc's own error and what to install.
  - Not run here: a real `nvcc`. PyPI's CUDA wheels ship only `ptxas`, and NVIDIA's download site is not
    reachable from the sandbox. The rerun on the A4000 is the real check.
- **Whisper** (`test_transcribe.py`, +4 tests):
  - PyAV 18.1.1 and earlier releases back to 14.2 accept `av.open(…, metadata_errors=…)`; 19.0.0 and
    19.1.0 raise the 2.2.0 error. Each version was installed and called here.
  - The pin resolves with faster-whisper 1.2.1 for Linux and Windows (`check_manifests`) and reaches
    installed engines through `top_up`.
  - A file PyAV cannot open is skipped and named. An error raised while decoding lazily is caught, and
    "Nothing was transcribed" names the first error.
- **House style** (`test_learn_style.py`, +1 test): both trainer command lines parse with ACE-Step's own
  `train.py` parser, vendored at the pinned commit 2e59c9d. The parser rejects the 2.2.0 command line
  with the same message as on the A4000. The stand-in trainer now requires the same arguments.
- **Installs:** gated weights are queued after the others (Parler's tokenizer first).
- **Smoke test:** `ensure` was run against a scripted `ol` for four cases: a fresh install, already
  installed, a failed download and a gated model, which became a SKIP with its licence page.
- **Suites:** worker 182 passed, 4 skipped (the same skips as 2.2.0: no GPU, no Hugging Face). The
  installed 2.2.1 `.deb` passed the desktop-app test, 25/25. The UI did not change, so the other UI
  suites were not rerun; their 2.2.0 results stand.

## 2.2.0 (2026-12-19): Audio suite

Run in the CPU sandbox: no NVIDIA GPU, and Hugging Face and the PyTorch wheel index are not reachable,
so the GPU engines' weights could not be downloaded here. What could run for real did; the rest was
checked against each project's code and tested with scripted stand-ins. The GPU smoke test (`audio tts
subtitles stems sfx style`) is the first real run of Parler, Whisper, Demucs' weights, MMAudio and the
house-style trainer.

- **Run for real (CPU):**
  - **Audio tools** (`test_audio_tools.py`, 11 tests): kiosk finishing of a song, a voice and a video's
    sound — every file at −16.0 ± 0.3 LUFS and true peak ≤ −0.9 dBTP **by ffmpeg's own EBU R128 meter**,
    silence trimmed, the video's length unchanged; a seamless loop whose wrap-around step is no larger
    than an ordinary sample step; the music bed measured **12 ± 1.5 dB** lower under a voice (in a band
    the voice does not reach) and back up in its pauses; a mix onto a video at the video's length; a
    lyric video (640×360, 300 frames, AAC) whose highlighted pixels grow word by word through a Hindi
    line; captions burned into the bottom of a video only, from an SRT and from Speech → Subtitles'
    map; timed-text round trips (LRC with offset and word stamps, SRT, VTT); fonts per script.
  - **Kokoro** (`test_tts.py`, real model files from its GitHub release): English and Hindi narration;
    by hand also an exhibit's texts spoken and packaged by the Exhibit packager (narration for English
    and Hindi, Kannada skipped with a warning, as Kokoro cannot speak it).
  - **Demucs** (`test_stems.py`): the real Demucs 4.1 library separating a song and a video's sound with an
    untrained model of the same architecture, saved in its Hugging Face layout; instrumental = all stems
    but the vocals.
  - Contact sheets checked by eye: lyric videos (landscape and portrait, four themes), Devanagari and
    Kannada shaping, wrapping, captions over video.
- **Against the projects' code:** parler-tts 0.2.3 (`from_pretrained`, `generate` with prompt ids and masks,
  its return value, `config.sampling_rate`), faster-whisper 1.2.1 (`WhisperModel` and `transcribe`
  arguments, `Segment` and `Word` fields), MMAudio at 974010a (`ModelConfig`, `FeaturesUtils`,
  `FlowMatching`, `generate`, `load_video`), ACE-Step's trainer (`train.py fixed` flags, `final/` output)
  and its LoRA controls (`load_lora`, `set_lora_scale`, `set_use_lora`; no LoRA with INT8).
- **Stand-ins** (`tests/fake_audio`): Kokoro and Parler (named-speaker descriptions, seeds, CPU fallback,
  gated-download hint, exhibit texts only where no recording exists); Whisper (subtitle sizing,
  word-timed LRC, translation switching to large-v3, the cuBLAS/cuDNN wheel folders on the library path,
  CPU fallback when the GPU libraries fail); MMAudio (versions, loops, a 19 s video scored in three
  overlapping pieces and muxed back); the house-style trainer (dataset from sidecars, `.lrc` and the
  shared description, LoKr/LoRA epochs, out-of-memory advice) and Text → Song using the style (the
  standard model, no INT8, the adapter loaded at the chosen strength, the trigger word in front).
- **Environments:** all six new engines resolve for Linux and Windows with `check_manifests`
  (MMAudio: Linux).
- **Worker suite: 170 passed**, 4 skipped (GPU integration runs, the real Text → CAD model).
- **Audio interface** (`audio_ui.py`, Chrome): **25/25** — the 2.1 song checks, plus the eight new tools
  in the Audio workspace, Text → Narration's 28 languages and its Indic Parler-TTS notice, Kannada
  narration captions from a `.vtt`, a video's `.srt` as a caption track, the six new engines with
  MMAudio labelled non-commercial, and no console errors.
- **Interface** (`ui_smoke.py`): **38/38** (27 tools, 16 templates, 22 engines). **Exhibits, archive,
  graphics, batch** (`exhibit_ui.py`): **21/21**. **Viewer formats:** **16/16**.
- **Desktop app** (WebKitGTK, the built `.deb`, whose adapters and worker match the source exactly): **25/25**,
  now with Kannada narration captions from a `.vtt` and a video's `.srt` as a caption track.
- **Source tarball:** extracted, `uv sync --frozen --extra test` from its lock file, then the audio, song,
  engine and environment tests: **85 passed**, 3 skipped (the real Kokoro and Demucs runs need those
  environments).
- **Not tested here:** Indic Parler-TTS, Whisper, Demucs' and MMAudio's real weights, and house-style
  training, all on the GPU: `scripts/gpu_smoke_test.sh audio tts subtitles stems sfx style`.

## 2.1.0 (2026-12-19): Audio

Run in the CPU sandbox. It has no NVIDIA GPU, and Hugging Face and the PyTorch wheel index are not
reachable from it, so ACE-Step's weights could not be downloaded or run here. The song engine was
checked against ACE-Step's own code at the pinned commit and with a scripted stand-in; the GPU smoke
test (`song`, `songedit`) makes the first real songs.

- **Against ACE-Step's source** (2e59c9d, parsed, not imported):
  - every function the adapter calls takes the parameters it passes: `generate_music`,
    `create_sample`, `initialize_service`, the LM's `initialize`, `get_lyric_timestamp`, and the
    GPU-tier and model-presence helpers;
  - every `GenerationParams` and `GenerationConfig` field it sets exists, and so does every GPU-tier
    attribute it reads;
  - the stand-in's dataclasses are generated from upstream's (72 and 9 fields), so an argument
    ACE-Step does not know fails in the tests as it would upstream.
- **Environment:** ACE-Step's lock file for Linux x86-64 and Python 3.11 resolves with
  `check_manifests` (139 packages, PyTorch 2.10.0). Not installed here: the PyTorch index is blocked.
- **Worker suite: 117 passed**, 4 skipped (GPU integration runs, the real Text → CAD model). New
  `test_song.py`, 7 tests:
  - a song from lyrics: two versions with seeds 7 and 8, sidecars in ACE-Step's repaint-cache format
    with the latents, timed lyrics, and the arguments (shift 3.0, 8 steps, planner, language, offline);
  - the checkpoints folder: weights linked to the downloads, code files real copies, downloads untouched;
  - from a description: the planner's lyrics, its plan used where the user set nothing; a 5 GB GPU
    refuses it with a clear message;
  - instrumental; XL on a 16 GB card (INT8 and offload); XL not downloaded; the planner falling back
    from vLLM to PyTorch; the 0.6B planner on an 8 GB card, and what happens without it;
  - failures that say what to do: no weights, incomplete weights, the model not loading, generation
    failing, no GPU, ACE-Step's save-memory mode;
  - editing: restyle, extend at the end and at the start, and redo a section, reusing the song's lyrics,
    style and language; a section outside the song; a song from elsewhere needing a style;
  - the pipelines' requirements and checks, the 50 languages equal to ACE-Step's list, the manifest's pins.
- **Audio interface** (`tests/ui/audio_ui.py`, new, Chrome): **18/18**, in three runs.
  - The Audio workspace and form: modes, 51 language options, the GPU notice.
  - The Library's Audio filter.
  - The song view: the player; a waveform that follows the test tune's loudness; four timed lines with
    Devanagari, the sung one highlighted; clicking a line or the waveform seeks; the song's details.
  - Send to → Song editing with the song as input; Engines' Audio section; no console errors.
- **Desktop app** (WebKitGTK, the built `.deb`): **23/23**, now with a song. GStreamer plays and decodes
  it: the 8 s length, the waveform and four lyric lines.
- **Interface** (`ui_smoke.py`): **38/38** (19 tools, 11 templates, 16 engines). **Exhibits, archive,
  graphics, batch** (`exhibit_ui.py`): **21/21**. **Viewer formats:** **16/16**.
- Unchanged since 2.0.0 and not rerun: the normal-map check (16/16) and the exhibit viewer (21/21).
- **Not tested here:** a real song. `scripts/gpu_smoke_test.sh song songedit` makes songs from lyrics
  and from a description and an instrumental, then extends, restyles and redoes a section.

## 2.0.0 (2026-12-18): Foundation + Exhibits

Run in the CPU sandbox: no NVIDIA GPU, so GPU engines are covered by the workstation smoke test
(`scripts/gpu_smoke_test.sh`, new cases `textcad mask exhibit archive svg`).

- **Worker suite: 110 passed**, 4 skipped (three GPU integration runs, and Text → CAD with the real
  model). New in `test_exhibit.py`:
  - SPZ write/read round trip (versions 2 and 3, SH degree 3) and size.
  - Splat filters on a synthetic object: surface, a plain top of large sparse splats (kept), a table,
    specks and a haze cluster (removed); the table band keeps 99 % of an object standing on it.
  - SVG sanitiser: scripts, event handlers, CSS, links, embedded images and foreign objects removed;
    inline styles become plain attributes; text kept; DOCTYPE/entities, broken paths, a missing
    viewBox and invisible drawings refused.
  - Text → SVG repair loop with a scripted model; shapes of the six new pipelines.
  - Batch digitisation with a fake engine: an object waits until stable, is processed, then archived
    with its CSV metadata; the bag lands in "OpenLift results"; changed photos are flagged; retry and
    forget.
  - Annotations and batch API.
  - With real environments (`OPENLIFT_PREVIEW_ENVS`): scan optimiser, splat finishing → exhibit →
    archive, Image → SVG.
- **Normal-map and Draco check** (`tests/ui/bake_render.py`, three.js in Chrome): **16/16**. A
  dome baked onto a flat mesh gives a normal map that leans the right way (+X red, +Y green). In
  three.js, light from +X and from +Y brightens the matching side, so the glTF convention is right.
  The JPEG, WebP and Draco versions render like the PNG one, and Draco + WebP is the smallest file.
- **Exhibit viewer** (`tests/ui/exhibit_viewer.py`, Chrome): **21/21**. The one-file exhibit from
  `file://`: one pin per hotspot, cards fly the camera to the hotspot's view, English, Hindi and
  Kannada titles and cards, narration buttons only where there is audio, the info panel, idle reset
  to the attract loop in the default language, and a touch ends it. The folder over `serve.py` and a
  splat exhibit (SPZ) load and draw. No console errors.
- **Turntable masking** on 36 synthetic turntable photos with ground truth:
  - Plain backdrop (OpenCV): IoU min 0.931, median 0.945.
  - AI (ISNet, CPU): IoU min 0.910, median 0.944, about 2.2 s a photo.
- **Camera solving without EXIF** (same 36 masked photos, no EXIF focal length): 5 to 11 photos
  placed with COLMAP's default focal guess, in five runs. With the new focal-length retries: **36/36**
  in both runs (the 1.3 × guess once, the 0.95 × guess once), about 30 s. With an EXIF focal length:
  36/36 on the first solve. Progress never goes back during the retries.
- **Masked training through the worker** (`photos_to_splat`, background "backdrop", 300 steps, CPU
  reference rasteriser): succeeded. 36 masks, 36/36 cameras, PSNR 19.5 dB on the training views.
  Projected into all 36 cameras, 97.8–99.5 % of the splats' opacity lands inside the true object
  outline, and 1 of 1,725 splats is mostly outside. A control with 200 background splats added fails
  the same check.
- **Archive**: the bag validates with `bagit` 1.9.0; the report renders four views a file.
- **Installer**: the new `segment` (ISNet download from GitHub, SHA-256 checked) and `vector` engines
  installed through the worker; `check_manifests` resolves every environment.
- **Interface** (`tests/ui/ui_smoke.py`, Chrome): **38/38**.
- **Files from elsewhere in the viewer** (`tests/ui/viewer_formats.py`): **16/16**.
- **Exhibit, archive, graphics and batch in the interface** (`tests/ui/exhibit_ui.py`, new): **21/21**.
  Scan optimiser from its workspace, measure and set the scale, hotspots in two languages with a view
  and a start view (saved by the worker, back when the file is opened again), exhibit packaged from
  the Viewer's button and opened, archival package from the Library's "Send to" (paradata names the
  job), Image → SVG shown in the Viewer, batch settings, a refused object with its reason, forget.
- **Desktop app** (WebKitGTK, `tests/ui/app_webdriver.py`, the built `.deb`): **22/22**. Includes the
  splat viewer, the new viewer tools placed under the controls, the Draco and KTX2 decoders, and the
  twelve file formats from 1.2.0.
- **Found and fixed by these tests:**
  - The floater filter removed a quarter of a test object: one spacing threshold for the whole scene
    also drops sparse regions. It now removes only groups of splats that touch nothing else.
  - The table band grew with stray splats far away (1 % of the whole extent); it is now the table's
    own thickness.
  - The Vector tracing engine was missing from the Engines page (no "Graphics" section).
  - The viewer's controls were stacked in a column and the measure/hotspot bar covered "Fit".
  - Double-clicking a Library tile could open another one: the details panel appeared on the first
    click and the grid moved under the second.
  - "Tested on" under Start showed the engine's run from another tool (the CAD engine's STEP export
    under the exhibit packager).
  - Camera-solve retries had a zero-width progress band.
- **Not tested here:** GPU engines (workstation smoke test), WebXR (no XR device here), Text → SVG
  with the real model (the `svg` smoke-test case runs it), very large scans (the optimiser's memory
  grows with the texture size: 8 M surface samples at 4096²).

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
