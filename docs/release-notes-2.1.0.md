OpenLift Studio turns photos, video and single images into **Gaussian splats, 4D splats, textured
meshes, stereo VR video, CAD files and game-ready assets**, takes them to the gallery floor as
**touch-screen and Quest exhibits** and to the archive as **BagIt packages**. 2.1 adds **songs and
background music**, made on your own PC. It runs open-source projects unmodified, at pinned versions,
each in its own environment, and works offline once the engines you choose are installed.

## Downloads

| File | For |
|---|---|
| `OpenLift.Studio_2.1.0_amd64.deb` | Debian, Ubuntu, Kubuntu: `sudo apt install ./OpenLift.Studio_2.1.0_amd64.deb` |
| `OpenLift.Studio-2.1.0-1.x86_64.rpm` | Fedora, openSUSE |
| `OpenLift.Studio_2.1.0_amd64.AppImage` | any x86_64 Linux: `chmod +x` it and run it |
| `openlift-studio-2.1.0-src.tar.gz` | source |

Updating from 2.0 keeps every installed engine and weight; nothing is rebuilt. The song engine
(ACE-Step 1.5) is new: install it from **Engines → Audio** (about 9 GB of Python packages and 10 GB
of weights, downloaded once).

## What's new: the Audio workspace

- **Text → Song** with [ACE-Step 1.5](https://github.com/ACE-Step/ACE-Step-1.5) (ACE Studio and
  StepFun; MIT code and weights; its model card allows commercial use of the music):
  - from **a description** (a local planner model writes the lyrics), from **your lyrics and a
    style**, or **an instrumental**;
  - vocals in the 50 languages ACE-Step lists, among them English, Hindi, Tamil, Telugu, Bengali,
    Punjabi and Sanskrit (Kannada, Malayalam, Marathi and Gujarati are not on its list);
  - several versions per run, WAV, FLAC or MP3, fades for exhibit loops;
  - each song comes with **timed lyrics** (`.lrc`) and a `.json` of how it was made (style, lyrics,
    tempo, key, seed, models).
- **Song editing:** restyle a song (cover), redo a section with new words or music, or make it
  longer. Songs made with Text → Song keep their lyrics and style, and start from their exact sound.
- **Songs in the Viewer:** a waveform to click through, lyrics that follow the song, and how it was
  made. The Library has an **Audio** filter; **Send to…** passes songs on.
- Models: standard 2B turbo with the 1.7B planner; optional XL (4B, 18.8 GB) for 16 GB GPUs with
  offloading; optional 0.6B planner for 6–12 GB GPUs.

## Good to know

- The song engine is **Linux-only** in OpenLift for now, and needs an NVIDIA GPU (6 GB+, 12 GB
  comfortable).
- It is marked **not yet tested on real hardware** until the GPU smoke test runs it:
  `scripts/gpu_smoke_test.sh song songedit`. In this release it was checked against ACE-Step's code
  and API at the pinned commit, with a scripted stand-in for the model.
- Check a song does not closely imitate an existing one before you publish it.

Full list of changes: [CHANGELOG.md](../CHANGELOG.md). Licences: [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
