# Changelog

## 2.7.2 — 2026-12-25 · Animated 3D models from video (ActionMeshV2)

**Not yet run on a GPU:** ActionMeshV2's own code was run here on a CPU with tiny stand-in weights (meshes), and the
splat path with a stand-in of the library, because gsplat builds only with CUDA. The GPU smoke test has new cases:
`animate4d` and `animate4dgs`.

### Video → animated 3D model (new engine: ActionMeshV2)

- A video of one subject that moves, an animal, a toy, a machine or a character, becomes a 3D model that moves the
  same way, with Meta's [ActionMeshV2](https://github.com/facebookresearch/ActionMeshV2), unmodified at a pinned commit.
- The model is made from the first frame, as shape only (ActionMeshV2's own TripoSG) or painted from that frame by
  TRELLIS.2. Or give your own GLB or OBJ: it follows the video and keeps its own textures. OpenLift's own GLBs (WebP
  textures, turned nodes, several parts) are made ready for it by themselves; compressed ones are refused with a reason.
- One animated GLB comes out: a skin of up to 1,024 joints, which plays everywhere, or one shape per frame (exact,
  larger). The motion of the 128 deformation nodes is kept too (`nodes.npz`), with a picture of what the model saw.
- **Which object** follows a named subject through a busy, real-world video: Grounding DINO finds it in the first
  frame, SAM 2.1 follows it frame by frame and keeps only the last frames in memory, so long clips fit.
- **Animated Gaussian splats** (optional: 4 GB of weights, TripoSplat's files, and gsplat, compiled on install).
  ActionMeshV2's splats are Y-up and OpenLift's are −Y-up: they are turned on the way in and out, spherical harmonics
  included, so they play in the Viewer as 4D splats.
- Frames are read at the video's own rate up to 30 per second (or 12, 24, 30), from a chosen moment, for up to a minute.
- Linux, NVIDIA GPU: 10 GB works, 16 GB is comfortable; below 24 GB the models wait in system memory until used.

### Also new

- **Text → animated 3D model**: a first frame is painted, filmed with a still camera on a plain background (FastWan 2.2
  or Wan 2.2), and animated.
- **Cut a subject out of a video** (Video): name it and get a transparent WebM, the subject on green, its mask and
  every frame as a transparent PNG.
- Packaged exhibits play animated GLBs in a loop, and the packager no longer simplifies them (which broke their skins).

### Licence

ActionMeshV2's code and weights are under Meta's FAIR Noncommercial Research License, which also covers what it makes:
research and non-commercial use only, with attribution. The Engines page labels the engine non-commercial.

## 2.7.1 — 2026-12-23 · Several pictures, and a smoke test that shows what it is doing

**Not yet run on a GPU:** as with 2.7.0, the new parts were tested with the real code and tiny or stand-in models only.

### Several pictures where the engine allows it

- **Image → 3D, true to the picture (Pixal3D)** takes up to four pictures of one object: the front first, then quarter
  turns to the right or left, or just the back. It uses Pixal3D's own multi-view mode and weights (optional, 22 GB in
  Engines → Pixal3D). The cameras for the turns are made for you, and every picture is framed so the object is as tall as
  in the front one. Each preview says which view it is, and ↑ moves a picture earlier.
- **Which object** cuts the named object out of every picture, not only the first.
- **Text → CAD** takes up to four photos, sketches or dimensioned drawings beside the description. Models that can see
  (Gemma 4, Qwen3.6) read them once: shape, features and the dimensions written in them. They also compare the finished
  part with them. Your description still decides the sizes. Other models say that the pictures were not used.
- **Text or picture → Video** takes up to three pictures of objects, animals or drawn characters. The first frame is made
  with them (FLUX.2 klein), then filmed. Photos of real people are not used.
- The one-picture tools (TRELLIS.2, TripoSG, TripoSplat, Hunyuan3D, PartCrafter, cadrille) say why they take one picture,
  and point to the tools that take more.

### Smoke test and Text → CAD (reported on 2.7.0: "stuck" at Text → CAD)

- `gpu_smoke_test.sh` shows each job's progress while it runs (it showed nothing until the job ended), and new
  model downloads as they happen.
- Text → CAD reads its long instructions once instead of on every attempt, stops "thinking" after 2 minutes, and starts no
  new attempt after 8 minutes once a part builds. When too little GPU memory is free and the model runs partly on the
  CPU, it says so and skips the thinking.

### Corrected

- Pixal3D's download was listed as 16.5 GB; it is 24 GB.
- Two pictures dropped onto a tool in quick succession kept only the second.

## 2.7.0 — 2026-12-22 · Pictures, video, animation, more 3D — and better songs and parts

Roadmap items 2.4 to 2.7 in one release: 17 new tools (46 in all), 6 new engines (30 in all) and 2 new
workspaces, Image Studio and Animation. Updating from 2.3.x keeps every installed engine and weight.

**What has not run yet:** every new engine is marked "not yet tested on real hardware". The code was run here
without a GPU, with the engines' real libraries and tiny random models, so calls, shapes and files are real,
but nobody has judged a picture, clip, song or part made by the full models. The GPU smoke test has new cases
for all of it. Details are in docs/TEST_REPORT.md.

### Better songs and parts

- **Prompt improver, optional.** ✨ *Improve now* under the text box of nine tools: a local language model writes
  a detailed version into the box, says what it assumed, and one click brings your own words back. *Improve my
  prompt first, every time I start* does it on every run; it is off until you tick it, and each tool remembers
  its tick. The improver is also a tool of its own.
- **Songs.**
  - The improver writes what ACE-Step sings best, measured on ACE-Step's own 200 example songs: complete lyrics
    with verses, chorus and bridge, sized to the length of the song (short sung lines, about 25 for 200 s), a
    style note in full sentences, tempo and key. Plans with too many words, or without a chorus, go back.
  - Two larger models, optional: **XL SFT** (4B, 50 steps, 18.6 GB) and the **4B planner** (7.9 GB). *Automatic*
    uses the best ones you have downloaded.
  - Versions are ranked by how clearly their words are sung (ACE-Step's own lyric alignment), the best first.
- **Text → CAD.**
  - **Gemma 4 12B** (7.9 GB) replaces Qwen2.5-Coder as the default model; **Qwen3.6 35B** (21.7 GB, for 16 GB GPUs
    with 32 GB RAM) is the better choice for parts and drawings. The older models keep working.
  - The part is measured and compared with the description: overall size, holes with their diameter, number and
    depth, round outsides, and every stated dimension. What does not match goes back to the model with the
    measured value; models with vision also look at the part from four sides.
  - The attempt that matches best is kept, not the last one. *Match* in the results says how much was found.
- **Text → SVG** uses the new models too, and can draw with OmniSVG.

### Image Studio (new workspace)

- **Text → Image**: FLUX.2 klein 4B, Z-Image Turbo, Qwen-Image 2512; styles, any shape, several versions, and
  seamless 360° pictures.
- **Edit a picture by instruction**: up to three pictures and one instruction (FLUX.2 klein, Qwen-Image-Edit 2511).
- **Change part of a picture**: paint over it or name it; remove (LaMa), add, change, or extend the picture.
  Several marked things are filled one by one at the photo's own sharpness, and everything further than a few
  pixels away keeps its original pixels.
- **Cut out** (BiRefNet) and **Enlarge** (Real-ESRGAN, 2–4 ×, tile by tile, seamless for 360° pictures).

### Video

- **Text or picture → Video**: 2–15 s at 24 fps with FastWan 2.2 5B, Wan 2.2 5B or HunyuanVideo 1.5. Without a
  picture the first frame is painted first; longer clips continue from their own last frame.
- **Enlarge and sharpen video**: SeedVR2 3B in groups of frames, or Real-ESRGAN frame by frame; the sound is kept.

### Animation (new workspace)

- **Story → Animated film**: a storyboard with characters that keep their look, then shots, clips, narration in
  English or 20 Indian languages or a cloned voice, music that dips under it, titles and subtitles. The
  storyboard can be made first (PDF and JSON), changed and given back; only what a change touches is made again.
- **Text → Body motion** (NVIDIA Kimodo) and **Video → Body motion** (MediaPipe, no GPU): BVH files and a moving
  mannequin or character. Only joint positions are kept from a video.
- **Motion → Character** puts any BVH file on any rigged character; UniRig, Mixamo, VRM, Unreal and Rigify
  skeletons are recognised by name, others by their shape.

### More 3D

- **Image → 3D, true to the picture** (Pixal3D), **Image → clean shape** (Hunyuan3D 2.1) and **Image → model in
  parts** (PartCrafter). They share the environments of TRELLIS.2 and TripoSG and install in a minute.
- **Which object**: every image → 3D tool can take one named thing out of a busy photo.
- **Text → 3D model**: draws the object or figure first, then builds it with the engine you choose.
- **360° picture or words → 3D place**: a panorama, a photo or a described place gets depth and hidden parts,
  as a splat and as a light mesh. The Viewer and the exhibit packager open it from the inside, in VR at eye
  height.

### People and safety

- Photos that show a face are not redrawn or animated, and no part that touches a person is repainted. Removing,
  cutting out, enlarging and tracing work on every photo.
- Every generated picture, and frames of every clip, pass a nudity check. Pictures carry their description, model
  and seed, and the IPTC mark for AI-made pictures; films say so in their credits.

### Interface

- Before and after with a slider, a painter for parts, motions with play and scrub, scenes seen from the inside,
  a storyboard gallery, and nine templates on Home with all 26 one click away.
- Weights that two engines use are downloaded and stored once, and removed only when no engine needs them.
- **Tested on:** twelve engines that passed your GPU smoke tests in 2.2 and 2.3 no longer say "not yet tested on
  real hardware"; each tool names its own run.

### Corrected

- **Licences.** `diso`, which TripoSG uses for every shape, is CC BY-NC 4.0, not Apache-2.0 as listed until now:
  TripoSG is non-commercial even with a transparent input picture. MMAudio was missing from the About page's
  "check before commercial use" list.
- The offline `.bvh`, `.spz` and painted-mask files are served by the worker like the other results.

### For developers

- Engines can be built on another engine's environment (`base` in the manifest); models can come from a plain URL
  with a SHA-256.
- A tool can name alternatives for a model (`a|b`: any one of them), and carry an improver kind.
- 9 new test files; `check_manifests.py` resolves layered engines with their base; a test compares every run in
  `gpu_smoke_test.sh` with the tools' real options.

## 2.3.2 — 2026-12-22 · IndicF5 speaks offline

In the 2.3.1 GPU run, IndicF5 installed. The rest of the `voices` case passed again: Clone a voice,
Chatterbox in English and Hindi (20 s and 19 s), and the voice changer.

- **IndicF5's first narration stopped while loading the model** (`LocalEntryNotFoundError`). IndicF5's
  model code, which runs from its Hugging Face repository, fetches files with `hf_hub_download` while
  loading:
  - its own weights and vocabulary, by its folder name: offline that is a local path, which the Hub
    library refuses as a repo id;
  - the Vocos vocoder (`charactr/vocos-mel-24khz`), which OpenLift had not downloaded.

  Now:
  - The vocoder (MIT, 54 MB, pinned at 0feb3fdd) is part of IndicF5's download. Engines → IndicF5, or
    the smoke test, fetches it without reinstalling anything.
  - The narration adapter answers those calls from the files already on disk, and everything else still
    goes to the offline Hub.
  - The IndicF5 stand-in now makes the same calls as the real model code, against the real
    `huggingface_hub` library offline.

## 2.3.1 — 2026-12-22 · IndicF5 installs

In the 2.3.0 GPU run, Clone a voice, Chatterbox (English and Hindi), the voice changer and Text → CAD all
passed. The 2.2.3 fixes held, and Text → CAD finished in 7 s.

- **IndicF5's install failed its verification:** "pyarrow requires NumPy 2.0 or newer, found 1.26.4".
  - IndicF5's code imports `datasets`, which imports pyarrow. pyarrow 26 and later need NumPy 2 at
    runtime but do not declare it, so the resolver paired the newest pyarrow with IndicF5's numpy
    1.26.4.
  - Importing each release beside numpy 1.26.4 showed pyarrow 25.0.0 to be the newest that works, so
    it is now pinned.
  - The same import test showed IndicF5's other compiled dependencies are fine with numpy 1.26.4:
    pandas 3.0.6, matplotlib, numba, scikit-learn, scipy, soxr, Pillow.
  - Your failed IndicF5 environment is rebuilt on the next install. Downloads come from the cache.
- **Guard.** `scripts/check_manifests.py` now fails an environment that resolves but cannot import: a
  NumPy-2-only release beside numpy 1.x. A unit test enforces the pyarrow pin for every numpy 1.x
  environment that pulls in `datasets` or pyarrow.

## 2.3.0 — 2026-12-22 · My voices: voice cloning

ElevenLabs-style voice cloning that runs entirely on this PC, with consent built in.

- **Voice → Clone a voice.**
  - From 10–60 s of one person speaking, Whisper's word timings find the clearest 6–15 s. The cut
    falls between words, so the transcript matches the audio exactly, which IndicF5 needs.
  - The reference is cleaned (24 kHz mono, level, fades) and saved to **My voices**
    (`<storage>/voices/<id>/`) with the speaker and their consent. Consent is required: "this is my
    own voice", or "the speaker agreed" plus their name; the adapter and the pipeline both refuse
    without it.
  - Voices move with the storage folder.
- **Text → Narration in a cloned voice** (engine "My voice (cloned)").
  - **Chatterbox Multilingual V3** (Resemble AI, MIT; pinned commit ab55923c, V3 weights at 5bb1f6ee)
    speaks 23 languages, including English and Hindi. Delivery maps to Chatterbox's exaggeration and
    CFG weight.
  - **IndicF5** (AI4Bharat, MIT weights, gated) speaks 11 Indian languages from the reference and its
    transcript.
  - Automatic picks Chatterbox wherever it speaks the language and IndicF5 for the Indian languages
    only it speaks; you can choose either.
  - Captions, subtitles and every downstream tool work as with the built-in voices.
- **Speech → Another voice** (voice changer).
  - Chatterbox's voice conversion re-speaks recordings and videos in one of My voices, keeping words,
    timing and intonation. Long audio is converted in pieces of up to 20 s, cut at quiet points and
    kept sample-exact.
  - "Keep the background" runs Demucs first and puts the music and sounds back underneath.
  - Videos keep their picture without re-encoding.
  - It reuses the multilingual download: no second gigabyte of weights.
- **Provenance.**
  - Every file made in a cloned voice carries Resemble AI's inaudible PerTh watermark; IndicF5's output
    gets the same watermark.
  - A `.voice.json` beside each file names the voice, the speaker, their consent and the engine.
- **UI.**
  - A voice picker lists My voices with each voice's language. Each voice has a card: play the
    reference, see whose voice it is and on what consent, or delete it.
  - The Clone a voice form asks for consent first.
  - API: `GET/PATCH/DELETE /api/voices`. A rename cannot alter the consent record.
- **GPU smoke test.** New `voices` case: clone the English narration, speak in it with Chatterbox in
  English and Hindi, change a video's voice with the background kept, then IndicF5 in Kannada
  (reported as SKIP with steps if gated).

## 2.2.3 — 2026-12-22 · Text → CAD repairs wrong arguments; Jobs → Clean up

House style passed in the 2.2.2 GPU run, which took 439 s and included a test song in the new style.

- **Text → CAD: "Workplane.workplane() got an unexpected keyword argument 'centered'".** This time the 7B
  model's last attempt passed an argument that CadQuery does not have. Now:
  - The instructions list the exact CadQuery 2.5 methods and argument names the model may use.
  - An error from a wrong argument carries the method's real parameters, so the model sees
    `workplane() takes (offset=0.0, invert=False, centerOption='ProjectedOrigin', origin=None)`. It also
    names the program line of the call itself; Python reports the chain's first line.
  - A targeted hint explains that `centered=` belongs to `.box()`, `.rect()`, `.cylinder()` and `.sphere()`.
  - The last-resort build now also drops arguments a method does not have, and tries up to four programs
    instead of two. In the 2.2.2 failure it would have built the whole intended part. `part.py` notes
    each dropped argument.
  - One worked example no longer uses `centered=`.
- **Jobs → Clean up.**
  - **Failed, cancelled and interrupted jobs**, or **finished jobs older than 7, 30 or 90 days**: OpenLift
    first shows how many jobs and how much disk space, then deletes the jobs and their folders after a yes.
  - Running and queued jobs are never touched. House style jobs are always kept, because Text → Song reads
    the style from their folder.
  - Links to your own files, such as the songs a style learned from, are removed as links; the files
    stay.
  - A **Failed (n)** filter lists the unsuccessful jobs to look through first.
  - API: `POST /api/jobs/cleanup` with `statuses`, `older_than_days` and `dry_run`.

## 2.2.2 — 2026-12-22 · The last two failures from the 2.2.1 GPU run

In the 2.2.1 run on the RTX A4000, llama.cpp compiled for the GPU even though a conda environment was
active, and Parler, Whisper and splat finishing passed. Two cases still failed; both are fixed.

- **Songs → House style finished without saving a style.** Without `--yes`, ACE-Step's trainer asks
  "Start training? [Y/n]". It read the end of its (empty) input, printed "Aborted." and exited 0 without
  training. Now:
  - `--yes --plain` are passed. They are options of `train.py` itself, so they go before `fixed`; the
    contract test against ACE-Step's real parser caught the first attempt, which put them after it.
  - The trainer's own `[FAIL] …` lines are reported. It also exits 0 after "0 steps", out-of-memory and
    other training failures.
  - The stand-in trainer now asks, and aborts, like the real one.
- **Text → CAD: "Chamfer requires that edges be selected", four attempts in a row with
  Qwen2.5-Coder 7B.** Reproduced with real CadQuery 2.5.2. Now:
  - The instructions say that `.fillet()` and `.chamfer()` act on the edges selected just before them, and
    a worked example (rounded plate with corner holes) shows `.edges("|Z").fillet(r)`.
  - Fix requests carry a targeted hint for that error and for five other common CadQuery errors
    (fillet or chamfer too large, no sketch to extrude, no solid yet, `.workplane()` on several faces,
    unknown methods).
  - Last resort: if every attempt fails, the two latest programs are built again, leaving out only the
    fillets or chamfers that OpenCascade cannot make. The part is delivered with a warning, and `part.py`
    lists the lines that were left out, to add in FreeCAD or CQ-editor.

## 2.2.1 — 2026-12-21 · Fixes from the first GPU run of the audio suite

Every failure and skip in the 2.2.0 GPU smoke test (RTX A4000, Kubuntu 24.04) is fixed.

- **Text → CAD and Text → SVG: llama.cpp could not be compiled for the GPU while a conda environment was
  active.** Installs passed the shell's settings to the compilers. The conda env's `nvcc`, compilers,
  `CUDA_HOME` and flags (`CC`/`CXX`, `CFLAGS`, `NVCC_PREPEND_FLAGS`, …) were mixed with the system's
  glibc 2.39 headers, and CMake's CUDA check failed with "'_Float32' does not name a type". Now:
  - Installs, downloads and jobs ignore an activated conda/mamba environment or virtualenv, and compiler
    or toolkit overrides from the shell. The install log names what was left out.
  - Only system CUDA toolkits are used; a conda env's `nvcc` is skipped. Settings → CUDA toolkit still
    chooses explicitly.
  - CMake is pinned to the chosen toolkit (`CUDACXX`, `CUDAToolkit_ROOT`).
  - A few-second nvcc check runs before a long GPU build. If the default C++ compiler does not work with
    that nvcc, a supported `g++-N` is used; if none does, the message says what to install.
- **Speech → Subtitles: "open() got an unexpected keyword argument 'metadata_errors'".** PyAV 19 (released
  12 December) removed an argument that faster-whisper 1.2.1 still uses. The Whisper engine now pins
  PyAV 18.1.1, and an installed engine gets it in seconds before its next job, with no reinstall. Errors
  raised while decoding are now caught per file, and "Nothing was transcribed" names the first one.
- **Songs → House style: the trainer stopped at once** ("the following arguments are required:
  --dataset-dir, --output-dir"). ACE-Step's `train.py fixed` needs both even with `--preprocess`, so both
  are now passed. A new test checks every trainer command line against ACE-Step's real argument parser
  at the pinned commit.
- **Indic Parler-TTS (gated).** Weights that are not gated, such as its tokenizer, now download before
  gated ones, so only the gated model waits for the licence. The message links the page where the
  licence is accepted.
- **GPU smoke test.**
  - A failed weight download now counts as a failed install; 2.2.0 ran the Parler cases anyway.
  - A gated model is reported as SKIP, with the steps to unlock it.
  - Splat finishing uses the masked splat when only the `mask` case ran.
  - An active conda env is noted in the log.

## 2.2.0 — 2026-12-19 · "Audio suite"

The Audio workspace grows from songs into a full set of sound tools for exhibits, films and kiosks.
Eight new tools, six new engines; the free ones are free and open source, and the two that are not
say so on their cards.

- **Text → Narration** (Kokoro and Indic Parler-TTS).
  - Kokoro 82M (Apache-2.0) runs on any CPU: English (American, British), Hindi, Spanish, French,
    Italian, Portuguese, Japanese and Mandarin, female and male voices.
  - Indic Parler-TTS (AI4Bharat, Apache-2.0, gated) speaks English and 20 Indian languages — Kannada,
    Tamil, Telugu, Malayalam, Marathi, Bengali, Gujarati, Odia, Assamese, Urdu, Sanskrit and more — in
    the model card's named voices, with a chosen delivery (warm, calm, lively, formal) and pace.
  - *Automatic* picks the engine by language. Sentence by sentence, with pauses, kiosk loudness, and
    SRT, WebVTT and LRC captions timed to each sentence. Files are named `<name>.<language>`.
- **The Exhibit packager speaks its own texts** (*Speak the texts*): the title and description, and
  every hotspot, in each of its languages that has no recording — Indic Parler-TTS for English, Hindi
  and Kannada, or Kokoro for English and Hindi on the CPU.
- **Speech → Subtitles** (faster-whisper 1.2.1, MIT): Whisper large-v3 turbo, large-v3 or small;
  SRT and WebVTT subtitles in balanced two-line cues, a transcript, word-timed LRC lyrics and a JSON
  of every word; translation into English; names and terms to prefer; optional captions burned into a
  copy of each video. Runs on NVIDIA GPUs (cuBLAS and cuDNN come as wheels) or the CPU.
- **Song → Stems** (Demucs 4.1, HTDemucs, fine-tuned or six-stem): vocals, drums, bass, other (guitar,
  piano), plus an instrumental without the vocals.
- **Text / Video → Sound effects** (MMAudio large 44.1 kHz): sounds and ambiences from a description,
  or a soundtrack in time with a silent video; videos longer than 12 s are scored in overlapping
  8-second pieces joined with equal-power crossfades; seamless loops; the video is written with the new
  sound (or the new sound mixed under its own).
- **Songs → House style** (experimental): learns a LoKr (fast) or LoRA from 8–20 songs with ACE-Step's
  own trainer, using each song's lyrics and description (from OpenLift's `.json`, `.lyrics.txt` or
  `.lrc`), then makes a test song. **Text → Song** takes a house style as an optional input with a
  strength; its trigger word goes in front of the description, as in training.
- **Kiosk-ready audio** (CPU): one integrated loudness for a whole batch (−16 LUFS kiosk, −20 gallery,
  −23 EBU R128, −14 streaming, or custom), a look-ahead true-peak limiter, silence trimming, fades,
  seamless loops, channels, sample rate and format (WAV, FLAC, MP3, Ogg, Opus, AAC), and a loudness
  report. Videos keep their picture untouched and in sync.
- **Narration + music mix** (CPU): the music bed dips automatically while the voice speaks
  (depth, speed and return set in dB and seconds), with an intro, a fading outro and looping; the mix
  can become a video's soundtrack.
- **Song → Lyric video** (CPU): 1080p, 720p, portrait, square or 4K MP4s with the line being sung
  filling in word by word (from LRC word or line timing, SRT or VTT), the lines around it, a title, a
  visualiser and a progress bar, over a theme, a blurred picture or a looping video. Latin, Devanagari,
  Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada and Malayalam are shaped with HarfBuzz and
  bundled Noto fonts (OFL), word by word, so mixed-script lines work.
- **Viewer:** narration and songs show captions from `.vtt` or `.srt` files when there is no `.lrc`;
  word-timed LRC shows cleanly; videos get a subtitle track from a `.vtt` or `.srt` of the same name.
  The worker reports which of these files exist (`/api/files/companions`), so nothing is fetched in vain.
- **Home:** five new templates (audio guide, film subtitles, sing-along video, kiosk sound, sound for a
  silent clip). New input kind *subtitles* (`.lrc`, `.srt`, `.vtt`).
- Engines that download single files from GitHub releases share one downloader that checks SHA-256
  (or MD5 where upstream only publishes that).
- GPU smoke test: `audio`, `tts`, `subtitles`, `stems`, `sfx` and `style` cases.

## 2.1.0 — 2026-12-19 · "Audio"

- **Audio workspace**, for songs and background music made on your own PC with
  [ACE-Step 1.5](https://github.com/ACE-Step/ACE-Step-1.5) (ACE Studio and StepFun; MIT code and
  weights; its model card allows commercial use of the music).
  - **Text → Song.** Three ways to start:
    - **a description**: a local planner model writes the lyrics and plans tempo, key and structure;
    - **your lyrics and a style** (`[Verse]`, `[Chorus]`… tags);
    - **an instrumental** from a style.
  - Vocals in all 50 languages ACE-Step lists, among them English, Hindi, Tamil, Telugu, Bengali,
    Punjabi, Urdu, Nepali and Sanskrit. Kannada, Malayalam, Marathi and Gujarati are not on its list;
    the tool says so.
  - Several versions per run, songs up to 8–10 minutes (ACE-Step's limit for the GPU), WAV, FLAC or
    MP3, fades for exhibit loops, and optional tempo, key, time signature and seed.
  - Each song is saved with timed lyrics (`.lrc`, from ACE-Step's lyric alignment) and a `.json` of how
    it was made: style, lyrics, language, tempo, key, seed, models. The `.json` and the song's latents
    are in the format ACE-Step's own repaint cache reads, so later edits start from the exact song.
  - **Song editing:**
    - restyle a whole song (cover), with how closely to follow the original;
    - redo a section with new words or music;
    - make it longer, at the end or the start.
    Songs made with Text → Song keep their lyrics, style and language for this.
  - Models:
    - the standard 2B turbo model with the 1.7B planner (about 10 GB, downloaded once);
    - an optional XL (4B) model, for 16 GB GPUs with offloading (18.8 GB);
    - an optional 0.6B planner for 6–12 GB GPUs.
    ACE-Step's own GPU tiers decide offloading and batch and length limits; the XL model is quantised to
    INT8 below 16 GB, as ACE-Step's documentation says it needs.
  - The environment is ACE-Step's lock file for Linux x86-64 and Python 3.11, pinned exactly (PyTorch
    2.10 with CUDA 12.8, and the prebuilt FlashAttention wheel ACE-Step uses).
  - Runs offline: ACE-Step's checkpoints folder is assembled from OpenLift's downloads with links, and
    downloads at run time are switched off.
- **Songs in the Viewer:** a waveform to click through, the player, lyrics that follow the song (click a
  line to play from it), and the song's style, tempo, key, language and seed. Copy the lyrics or the
  style for the next version. The Library has an **Audio** filter; **Send to…** passes a song to Song
  editing or to the exhibit packager as narration.
- Home has a template for a theme song; the search finds the song tools by "song", "music", "lyrics",
  "jingle" or "suno".
- The GPU smoke test has `song` and `songedit` cases: Hindi + English lyrics, a song from a
  description, an instrumental loop, then extend, restyle and redo a section.

## 2.0.0 — 2026-12-18 · "Foundation + Exhibits"

- **Exhibits & Archive workspace**, for taking scans from capture to the gallery floor and the archive.
  - **Scan optimiser.** Turns a heavy photogrammetry or scan mesh into a real-time model.
    - The mesh is decimated and re-unwrapped (xatlas), and the original's colour and fine detail are
      baked into a texture and a tangent-space normal map.
    - Optional Draco geometry and WebP textures, plus two lighter LODs.
    - Presets: kiosk PC (500k triangles, 4K textures), web (250k, 2K, compressed) and Quest/mobile
      (150k, 2K, compressed).
    - Coordinates are kept, so hotspots made on the original still fit.
  - **Splat finishing.** Removes floaters, transparent and giant splats, crops (automatic core, sphere
    or box) and can remove the table or floor the object stands on.
    - Floaters are splats, or small groups of them, that touch nothing else (each splat's size
      counts). Smooth, plain surfaces covered by a few large splats are kept; a spacing threshold
      would remove them.
    - The table's band is the plane's own measured thickness, so an object standing on it loses only
      a thin slice.
    - Can reduce the colour bands.
    - Writes a compressed **SPZ** (Niantic's open format, version 3), about a tenth of a PLY.
  - **Viewer tools.**
    - **Measure:** click two points.
    - **Set the real scale** from a known length.
    - **Hotspots:** click the model to add one, with a title and text in English, Hindi and Kannada,
      narration per language and a camera view. A start view can be set too.
    - Saved with the file and used by the packager.
  - **Exhibit packager.** An offline touch-screen exhibit:
    - turn and zoom by touch; hotspot pins that open a card and fly the camera to their view;
    - a language switch, narration, an attract loop and an automatic reset after the idle time;
    - **WebXR on Meta Quest**, placing the object at its real size in the room (passthrough AR) or in VR.
    - Delivered as **one HTML file** that opens offline in any browser and in kiosk mode, plus a folder
      in the `openlift-exhibit/1` format (exhibit.json, assets, serve.py, README) for OpenExhibit
      Studio, tablets on the museum network and the Quest browser, and a zip.
  - **Archival package.** A **BagIt** bag (RFC 8493) holding:
    - glTF and PLY copies of meshes, plus splats and CAD files;
    - Dublin Core `metadata.json`;
    - `paradata.json` with every job, step, engine version, model weight, setting, hardware and run time;
    - SHA-256 fixity;
    - a printable **digitisation report** with four views of each object.
- **Batch digitisation** (new page). Watches a folder with one subfolder per object.
  - When a subfolder stops changing, it runs the chosen capture tool and then the archival package.
    The results and report go to a results folder.
  - Per-object metadata can come from a CSV. Objects can be retried or forgotten.
  - It continues after a restart.
- **Turntable masking** in Photos / video → Gaussian splat, with a new "Background" setting:
  - **Remove a plain backdrop.** OpenCV, no AI. It learns the backdrop colours from each photo's
    border, refines the edge with GrabCut, and fills only small holes, so the backdrop seen through
    loops stays background.
  - **Remove any background (AI).** The ISNet model runs with ONNX Runtime on the CPU (new
    "Background masking" engine, Apache-2.0 weights). With a plain backdrop it also drops the
    turntable top.
  - The masks go to COLMAP (features only on the object) and to training: the background is trained as
    transparent, with a random background colour on each step.
- **Camera solving for photos without EXIF** (exported, edited or rendered images, any pipeline that
  runs COLMAP):
  - Same-size photos without an EXIF focal length now share one camera (COLMAP's "single" mode).
  - When fewer than 80 % of the photos are placed, COLMAP solves again with explicit focal-length
    guesses (0.95, 1.3 and 0.7 × the image width) and keeps the solve that places the most photos.
    Repeating the same solve gave about the same result (10, 10 and 11 photos).
  - On a 36-photo masked turntable without EXIF: 5–11 photos placed before, 36 now (with the 0.95 ×
    or 1.3 × guess).
- **Graphics workspace.**
  - **Text → SVG:** the local coding model draws plain SVG 1.1, which is checked and repaired like
    Text → CAD. Output has named groups, real editable text, gradients, and no CSS, filters, scripts
    or links, so CorelDRAW, Inkscape and Illustrator open it fully editable.
  - **Image → SVG:** traces pictures into editable colour shapes with VTracer (new "Vector tracing"
    engine).
  - Both can set a print size in mm.
- **New interface.**
  - **Home** offers a search box ("3D from a photo", "STEP", "VR video"), ten templates and every tool
    grouped by workspace, with recent results and a summary of this PC.
  - **Workspaces** (3D Studio, Capture & Reconstruct, Video, CAD Studio, Characters, Exhibits &
    Archive, Graphics) show one tool at a time: inputs on the left, the current run in the middle,
    settings on the right and the tool's history below.
  - **Ctrl+K** finds tools, pages, templates, jobs and results.
  - Files dropped on the window go to the open tool, or the app asks which tool should take them.
  - A status bar shows GPU, VRAM, RAM, CPU, free storage and the queue.
  - Results have **Send to…** for the tools that accept them.
- **Library**: every result and every added file in one place.
  - Filters by kind, favourites, tags and notes.
  - Thumbnails, which the Viewer captures the first time a model is opened.
  - "How it was made" for each item.
- **Engines** (formerly Models) shows how each engine fits this PC.
  - **Hardware check:** GPUs (NVIDIA, AMD, Intel), CPU, RAM, CUDA, precisions, a hardware tier, and a
    notice when the hardware changes.
  - **Verdict per engine and per tool:** compatible, optimised, slow, experimental, insufficient VRAM
    or RAM, missing CUDA toolkit, unsupported GPU or OS — always with the reasons.
  - **Licence class per engine:** FOSS, open-weight, non-commercial, research-only, restricted.
  - **"Tested on"** line: the validated hardware and real run times from the GPU smoke test, per tool.
    An engine tested through one tool does not make its other tools "tested".
- **Provenance**: every job records the app version, each engine's recipe fingerprint, pinned sources
  and weights (repo and commit) with licences, a hardware summary, peak GPU memory and RAM, and the
  run time.
- **Text → CAD part** (new tool, CAD Studio):
  - Describe a part with its dimensions. A local Qwen2.5-Coder model (7B or 14B, Apache-2.0, on
    llama.cpp) writes a CadQuery program.
  - OpenLift builds and checks the program in a sandbox (restricted imports, a time limit, solid and
    validity checks) and sends any error back to the model to fix, up to 4 attempts.
  - Outputs: `part.py` (editable), `part.step` and `part.stl` in millimetres, plus the log of attempts.
  - Runs on the GPU (about 6 GB for 7B, 12 GB for 14B) or, slower, on the CPU.
- **Fixed from the 1.2.0 GPU smoke test:**
  - CAD export after TRELLIS.2, TripoSG or a splat mesh now simplifies to its own STEP triangle
    budget (new advanced setting, 40,000 by default). TRELLIS.2's triangle count had reached the CAD
    tool, which wrote a 282,658-facet STEP.
  - UniRig's progress bar no longer jumps back when a stage prints several progress bars.
- Messages that pointed to "Models" now say "Engines".
- Security: SVG files are served with a sandboxing Content-Security-Policy, and the SVG tools strip
  scripts, event handlers and external references.
- [docs/ROADMAP.md](docs/ROADMAP.md) describes what comes next and which engines go to which
  hardware tier.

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
