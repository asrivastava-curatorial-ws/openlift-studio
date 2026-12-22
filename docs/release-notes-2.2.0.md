OpenLift Studio turns photos, video and single images into **Gaussian splats, 4D splats, textured
meshes, stereo VR video, CAD files and game-ready assets**, takes them to the gallery floor as
**touch-screen and Quest exhibits** and to the archive as **BagIt packages**. 2.2 completes the
**Audio workspace**: narration in English and 20 Indian languages, subtitles, stems, sound effects,
house styles for songs, lyric videos and kiosk-ready sound — all made on your own PC. It runs
open-source projects unmodified, at pinned versions, each in its own environment, and works offline
once the engines you choose are installed.

## Downloads

| File | For |
|---|---|
| `OpenLift.Studio_2.2.0_amd64.deb` | Debian, Ubuntu, Kubuntu: `sudo apt install ./OpenLift.Studio_2.2.0_amd64.deb` |
| `OpenLift.Studio-2.2.0-1.x86_64.rpm` | Fedora, openSUSE |
| `OpenLift.Studio_2.2.0_amd64.AppImage` | any x86_64 Linux: `chmod +x` it and run it |
| `openlift-studio-2.2.0-src.tar.gz` | source |

Updating from 2.1 keeps every installed engine and weight; nothing is rebuilt. The new engines install
from **Engines → Audio** when you first use their tools.

## What's new

| Tool | Engine | GPU |
|---|---|---|
| **Text → Narration** — captions timed to every sentence | Kokoro (Apache-2.0), Indic Parler-TTS (Apache-2.0, gated) | Kokoro: none; Parler: 4 GB, or CPU |
| **Exhibit packager: Speak the texts** — description and hotspots, per language | as above | as above |
| **Speech → Subtitles** — SRT, WebVTT, word-timed LRC, transcript, English translation, burned-in captions | faster-whisper (MIT) | 4 GB, or CPU |
| **Song → Stems** — vocals, drums, bass, other (or 6), instrumental | Demucs v4 (code MIT; weights: licence unclear) | 4 GB, or CPU |
| **Text / Video → Sound effects** — from a description, or matching a silent clip | MMAudio (code MIT; weights **CC BY-NC 4.0**) | 8 GB |
| **Songs → House style** (experimental) — then use it in Text → Song | ACE-Step 1.5's own trainer (LoKr / LoRA) | 16 GB |
| **Kiosk-ready audio** — one loudness, safe peaks, loops, formats; videos keep their picture | FFmpeg, pyloudnorm | none |
| **Narration + music mix** — the music dips under the voice; onto a video | FFmpeg | none |
| **Song → Lyric video** — word-by-word karaoke, visualiser, Indian scripts | FFmpeg, Pillow + HarfBuzz, Noto fonts | none |

The Viewer shows captions with narration and songs, and subtitles beside a video as a caption track.

## Good to know

- **Licences.** Kokoro, Indic Parler-TTS, Whisper and the audio tools are free and open, commercial
  use included. **MMAudio is non-commercial** (fine for museum exhibits and education, not for paid
  work), and **Demucs' weights have no clear licence** (fine for in-house work; check before selling
  separated tracks). The Engines page labels both.
- **Indic Parler-TTS is gated**: accept AI4Bharat's terms on its Hugging Face page and add a token in
  Settings before downloading it.
- ACE-Step (songs, house styles) and MMAudio are installed on Linux only for now.
- **Tested here:** the audio tools and Kokoro ran end to end in OpenLift's test environment (CPU), with
  loudness checked by an independent EBU R128 meter; Demucs ran with the real library and an untrained
  model; Parler, Whisper, MMAudio and the house-style trainer were checked against their code and
  tested with scripted stand-ins. Every engine is marked **not yet tested on real hardware** until the
  GPU smoke test runs it: `scripts/gpu_smoke_test.sh audio tts subtitles stems sfx style`.

Full list of changes: [CHANGELOG.md](../CHANGELOG.md). Licences: [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
