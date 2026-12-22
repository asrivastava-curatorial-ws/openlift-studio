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

## 2.4 — Image Studio

Text/image → image, inpainting, upscaling and background removal:

- 16 GB: FLUX.1-schnell, and Qwen-Image through Nunchaku INT4 or GGUF with offload;
- big-GPU tiers: Qwen-Image in bf16.

## 2.5 — Animation and production

- Storyboard → shot list → sequential generation, with animation-style presets.
- Motion: HY-Motion 1.0 and Puppeteer are added as Experimental, and only after a 16 GB run. The
  16 GB fallback is video pose (MediaPipe) → BVH → retarget onto UniRig skeletons.

## 2.6 — Video

- 16 GB: Wan 2.2 TI2V-5B, HunyuanVideo 1.5 (offload) and LTX-Video 2B. Clips of about 5 s, chained
  from the last frame for 15 s.
- Kept for bigger PCs: Wan 2.2 14B, LTX-2 and HunyuanVideo 13B, each enabled per tier after a real run.

## 2.7 — More 3D

All candidates; each needs a licence check and a 16 GB run:

| Candidate | Use | Notes |
|---|---|---|
| Hunyuan3D 2.1 | shape generation | texturing needs a bigger card |
| PartPacker | part-level generation | |
| Pixal3D | 3D generation | |
| SAM 3D Objects | 3D from a selected object | 16 GB fallback: SAM 2 masks + TRELLIS.2 |
| HunyuanWorld 1.0 | world generation | 16 GB fallback: panorama → depth → splat |
| Refin3R | refining reconstructions | |
| Hi3D | mesh refinement | big-GPU tier only |
| OmniSVG | text / image → SVG | Apache-2.0; built on Qwen2.5-VL |

## Planned placement by tier

To be confirmed by a real run before an engine leaves Experimental:

| Area | 16 GB (reference) | 24–32 GB | 48 GB+ |
|---|---|---|---|
| Text → CAD | Qwen2.5-Coder 7B / 14B Q4 | Qwen2.5-Coder 32B or Qwen3-Coder 30B-A3B | same, higher precision |
| Image | FLUX.1-schnell, Qwen-Image INT4 | Qwen-Image FP8 | Qwen-Image bf16 |
| Video | Wan 2.2 5B, HunyuanVideo 1.5 (offload) | Wan 2.2 14B FP8, LTX-2 | Wan 14B / HunyuanVideo bf16 |
| 3D | TRELLIS.2 512/1024, TripoSG, TripoSplat | Hunyuan3D 2.1 with texture | SAM 3D Objects, Hi3D |

## Infrastructure

- **Mirrors fallback for upstream sources.** Pin tags `openlift-pin-<sha>`, a mirror list per recipe,
  and `git config url.<mirror>.insteadOf`. A vanished GitHub repository then never blocks an install.
- **Remote GPU.** Send jobs to another PC's worker on the LAN, using its token.
- **Engine SDK** and recipe documentation, so other people can add engines.
- **Hindi and Kannada UI.**
- **Tactile replicas.** Watertight repair, a printability check and 3MF.
- **Mirrored exhibit kiosks.** Several touch screens showing one exhibit from a single PC.
- **Deviation heatmaps.** Scan vs scan or CAD, for conservation monitoring.
