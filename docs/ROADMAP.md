# Roadmap

OpenLift stays offline, FOSS-first and hardware-aware. Every engine runs upstream code unmodified at a
pinned version in its own environment. Each engine records the hardware it was validated on
(`validation` in its manifest). A new engine is shown as **Experimental** until it passes a real run
on the reference PC, an RTX A4000 16 GB ("consumer plus" tier).

Hardware tiers (main GPU's VRAM): CPU only · basic 3.5 GB · entry 7 GB · consumer 10 GB ·
consumer plus 14 GB · professional 20 GB · advanced 28 GB · workstation 40 GB · enterprise 64 GB.

## 2.0 — Foundation and exhibits (released)

- Interface: Home, workspaces, Library, Engines, Ctrl+K search, drag and drop, and a status bar.
- Hardware tiers, a compatibility verdict and licence class for each engine, and provenance for every
  job.
- **Text → CAD.** Qwen2.5-Coder writes CadQuery; OpenLift builds it, checks it and repairs it.
- **Exhibits & Archive.** A capture → exhibit workflow, like the service Refinery3D offers:
  - scan optimiser (decimate, normal-map bake, Draco/WebP, LODs);
  - splat finishing (floaters, crop, table removal, SPZ);
  - Viewer hotspots, measuring and scale;
  - exhibit packager (one offline HTML file plus an `openlift-exhibit/1` folder, three languages,
    narration, attract loop, idle reset, WebXR on Quest);
  - BagIt archival package with metadata, paradata and a digitisation report;
  - batch digitisation from a watched folder;
  - turntable / backdrop masking.
- **Graphics.** Text → SVG and Image → SVG, editable in CorelDRAW, Inkscape and Illustrator.
- Fixed from the 1.2.0 GPU smoke test: CAD export uses its own STEP budget, and UniRig's progress no
  longer jumps back.

### Not in 2.0, still planned for the exhibit track

- **KTX2 (Basis) textures.** They need the Basis Universal encoder (gltfpack or KTX-Software); WebP and
  JPEG are used for now.
- **SOG and streamed-LOD splats** via PlayCanvas splat-transform (MIT), for very large scenes.
- An OpenExhibit Studio loader for `openlift-exhibit/1` folders. Until then, add the exhibit as a web
  page: its index.html or the one-file HTML.

## 2.1 — Audio: songs (released)

- **Text → Song** and **Song editing** with ACE-Step 1.5 (MIT code and weights): songs with vocals in
  50 languages, or instrumentals, from a description or your own lyrics; restyle a song, redo a
  section, make it longer. Timed lyrics and a record of how each song was made.

### Still planned for songs

- **YuE2** (HKUST, M-A-P) as a second song engine, once the licence of its weights is checked.
- ACE-Step's base-model tasks: add one instrument track to a song, separate a track, complete a
  sketch (they need the separate base model).

## 2.2 — Audio suite (released)

- **Text → Narration** with Kokoro (Apache-2.0, any CPU; English, Hindi and seven more) and Indic
  Parler-TTS (Apache-2.0; English and 20 Indian languages, named voices), with sentence-timed captions.
  The **Exhibit packager speaks its own texts** in each language without a recording.
- **Speech → Subtitles** with faster-whisper (MIT): SRT, WebVTT, word-timed LRC, transcripts,
  translation into English, captions burned into videos.
- **Song → Stems** with Demucs v4 (code MIT; weights without a clear licence, labelled).
- **Text / Video → Sound effects** with MMAudio (code MIT; weights CC BY-NC 4.0, labelled
  non-commercial): from a description, or matching a silent video, long clips in crossfaded pieces.
- **Songs → House style**: LoKr / LoRA training with ACE-Step's own trainer, used by Text → Song.
- **Kiosk-ready audio**, **Narration + music mix** and **Song → Lyric video** (FFmpeg, pyloudnorm,
  Pillow with HarfBuzz and Noto fonts): EBU R128 loudness, true-peak limiting, seamless loops,
  ducking, karaoke-style videos in Indian scripts.

### Still planned for speech and language

- **Translation of labels and captions** with IndicTrans2 (MIT) for English ↔ 22 Indian languages;
  subtitles in more languages than Whisper's English translation.
- A permissively licensed sound-effects model (Stable Audio 3 is community-licensed; Woosh,
  ThinkSound and PrismAudio are non-commercial or research-only today).
- ~~Voice cloning for narration in a curator's own voice~~: done in 2.3 (Chatterbox, IndicF5).

## 2.3 — My voices (released)

Voice cloning with consent: Clone a voice, narration in a cloned voice (Chatterbox Multilingual V3,
23 languages; IndicF5, 11 Indian languages) and the voice changer (Chatterbox voice conversion with
Demucs), all watermarked with PerTh.

### Still planned for voices

- **Dubbing**: a video's speech transcribed (Whisper), translated (IndicTrans2) and re-spoken in the
  speaker's own cloned voice, timed to the picture, over the original background (Demucs).
- **Dialogue**: a script with several speakers, each line in one of My voices, for audio guides and plays.
- Cloned voices in the Exhibit packager's spoken texts.
- Singing in a cloned voice (Seed-VC's singing voice conversion; GPL-3.0).

## 2.7 — Pictures, video, animation and more 3D (released)

2.4 to 2.7 were built together and came out as one release. Everything new is marked as not yet tested on
real hardware until the GPU smoke test has run it on the reference PC.

### Songs and Text → CAD, better (asked for after 2.3)

- **Prompt improver**, optional and off until ticked: a local language model writes the full song (lyrics,
  style note, tempo, key), the complete specification of a part, or the detailed prompt of a picture, an
  edit, a video, a motion, an object or a place. Its result can be read and changed before anything is made.
- **Stronger models:** Gemma 4 12B by default and Qwen3.6 35B as an option for CAD, drawings and writing;
  ACE-Step's XL SFT model and 4B planner for songs. Song versions are ranked by how clearly they are sung.
- **Text → CAD checks itself:** size, holes, round outsides and every stated dimension are measured on the
  finished part and compared with the description; models with vision look at it from four sides.

### 2.4 — Image Studio

Text → Image (FLUX.2 klein 4B, Z-Image Turbo, Qwen-Image 2512; 360° pictures), Edit by instruction
(FLUX.2 klein, Qwen-Image-Edit 2511), Change part of a picture (LaMa, FLUX.2 klein; painted, or found by name
with Grounding DINO and SAM 2.1), Cut out (BiRefNet), Enlarge (Real-ESRGAN).

- FLUX.1-schnell, planned here earlier, was replaced by FLUX.2 klein 4B: newer, also Apache-2.0, and it
  edits as well.
- The Qwen models run as 4-bit GGUF with the text encoder moved out of the way, not through Nunchaku.

### 2.5 — Animation and production

Story → Animated film (storyboard → shots → clips → narration, music, subtitles, titles), Text → Body motion,
Video → Body motion, Motion → Character.

- **NVIDIA Kimodo** makes motion from text, instead of HY-Motion 1.0: that needs 24 to 26 GB.
- **Not added: Puppeteer.** It is tied to an old PyTorch; UniRig already rigs characters here.
- The planned fallback, video pose → BVH → retarget, is there and needs no GPU.

### 2.6 — Video

Text or picture → Video with FastWan 2.2 5B (3 steps), Wan 2.2 5B and HunyuanVideo 1.5 (480p, from a
picture), 2 to 15 s chained from the last frame; Enlarge and sharpen video with SeedVR2 3B.

- **Not added: LTX-Video 2B** (its licence was not reviewed, and Wan and Hunyuan cover the same use) and
  **LTX-2.x** (laid out for 32 GB cards).

### 2.7 — More 3D

| Candidate | Verdict | Why |
|---|---|---|
| Pixal3D | added | MIT; shares TRELLIS.2's environment. Textures use nvdiffrast: non-commercial |
| Hunyuan3D 2.1 | added, shape only | 10 GB. Texturing needs 21 GB; TRELLIS.2 can paint the shape. Not licensed in the EU, the UK and South Korea |
| PartPacker | PartCrafter instead | PartPacker's licence is non-commercial; PartCrafter is MIT and separates 2 to 16 parts |
| SAM 3D Objects | its fallback instead | it needs 32 GB. *Which object* finds a thing by name (Grounding DINO + SAM 2.1) for every image → 3D engine |
| HunyuanWorld 1.0 | its fallback instead | 360° picture → distances (MoGe-2) → hidden parts (LaMa) → splat and mesh, seen from the inside |
| OmniSVG | added | 1.1 8B, Apache-2.0: Text → SVG and Image → SVG → redraw |
| Hi3D | not added | v1.0 has a licence of its own; its top setting was validated on a 96 GB card, and its memory use on smaller ones is not documented |
| Refin3R | not added | no public release was found |

### Still planned

- Texturing for the shape-only engines without TRELLIS.2 (Hunyuan3D 2.1's painter on 24 GB cards).
- Lip movement and camera paths in films; sound effects per shot with MMAudio.
- Hands and faces in Video → Body motion.
- Wan 2.2 14B, LTX-2.x and Qwen-Image in full precision, each enabled per tier after a real run.

## 2.7.1 and 2.7.2 — Several pictures, and animated 3D models (released)

- **2.7.1.** Pixal3D from up to four pictures; photos and drawings beside Text → CAD; pictures of things to show in a
  video.
- **2.7.2.** **Video → animated 3D model** with Meta's ActionMeshV2: a model made from the first frame (shape only, or
  painted by TRELLIS.2) or your own, as an animated GLB or an animated Gaussian splat. *Which object* follows a named
  subject with SAM 2.1's video model. **Text → animated 3D model**, and **Cut a subject out of a video**. Exhibits play
  animated models. ActionMeshV2 is non-commercial, outputs included.

### Still planned for animated models

- **Streamed levels of detail for very large splats** (Gaussian-Splat-Lite's approach): 2.8, once it is clear how large
  the scans to show are.
- Animated splats in exhibits (the packager takes one splat for now).
- Several subjects in one video, each its own model.
- Rigging an ActionMeshV2 result with UniRig, so it can take other motions too.

## Placement by tier

An engine leaves "not yet tested" after a real run on that kind of PC:

| Area | 16 GB (reference) | 24–32 GB | 48 GB+ |
|---|---|---|---|
| Text → CAD, writing | Gemma 4 12B Q4, Qwen3.6 35B-A3B Q4 (part of it in RAM) | Qwen3.6 35B-A3B on the GPU | same, higher precision |
| Image | FLUX.2 klein 4B, Z-Image Turbo, Qwen-Image 4-bit | Qwen-Image FP8 | Qwen-Image bf16 |
| Video | FastWan / Wan 2.2 5B, HunyuanVideo 1.5 480p | Wan 2.2 14B FP8, LTX-2.x | Wan 14B / HunyuanVideo bf16 |
| Motion | Kimodo (text encoder in RAM), MediaPipe | Kimodo on the GPU, HY-Motion 1.0 | — |
| Animated 3D | ActionMeshV2 (models wait in RAM until used) | ActionMeshV2 all on the GPU | — |
| 3D | TRELLIS.2 512/1024, Pixal3D, TripoSG, TripoSplat, Hunyuan3D 2.1 shape, PartCrafter | Hunyuan3D 2.1 with texture | SAM 3D Objects, Hi3D |

## Infrastructure

- **Mirrors fallback for upstream sources.** Pin tags `openlift-pin-<sha>`, a mirror list per recipe,
  and `git config url.<mirror>.insteadOf`. A vanished GitHub repository then never blocks an install.
- **Remote GPU.** Send jobs to another PC's worker on the LAN, using its token.
- **Engine SDK** and recipe documentation, so other people can add engines.
- **Hindi and Kannada UI.**
- **Tactile replicas.** Watertight repair, a printability check and 3MF.
- **Mirrored exhibit kiosks.** Several touch screens showing one exhibit from a single PC.
- **Deviation heatmaps.** Scan vs scan or CAD, for conservation monitoring.
