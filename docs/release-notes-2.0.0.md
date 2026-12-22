OpenLift Studio turns photos, video and single images into **Gaussian splats, 4D splats, textured
meshes, stereo VR video, CAD files and game-ready assets**. From 2.0 it can also take them to the
gallery floor as **touch-screen and Quest exhibits**, and to the archive as **BagIt packages with a
digitisation report**. It runs open-source projects unmodified, at pinned versions, each in its own
environment, and works offline once the engines you choose are installed.

## Downloads

| File | For |
|---|---|
| `OpenLift.Studio_2.0.0_amd64.deb` | Debian, Ubuntu, Kubuntu: `sudo apt install ./OpenLift.Studio_2.0.0_amd64.deb` |
| `OpenLift.Studio-2.0.0-1.x86_64.rpm` | Fedora, openSUSE |
| `OpenLift.Studio_2.0.0_amd64.AppImage` | any x86_64 Linux: `chmod +x` it and run it |
| `openlift-studio-2.0.0-src.tar.gz` | source |

Updating from 1.x keeps every installed engine and weight; nothing is rebuilt. The CAD tools get one
small package (DracoPy) added in seconds the first time they run.

## What's new

- **A new interface.**
  - Home with search and templates.
  - Workspaces with one tool at a time: inputs, the current run, settings and history.
  - Library with thumbnails, tags and "How it was made".
  - Ctrl+K, drag and drop, and a status bar.
- **Engines page.** It checks your hardware (GPU, VRAM, RAM, CUDA, precisions) and sorts your PC into a
  tier. Every engine and tool shows whether it fits and why, its licence class, and the hardware it
  was tested on.
- **Text → CAD.** Describe a part with its dimensions. A local Qwen2.5-Coder model writes CadQuery,
  OpenLift builds and checks it (repairing errors automatically), and you get `part.py`, STEP and STL in
  millimetres.
- **Exhibits & Archive.**
  - **Scan optimiser:** decimation, a baked colour texture and normal map, Draco/WebP and LODs, with
    presets for kiosk, web and Quest.
  - **Splat finishing:** floaters, crop, table removal, and compressed SPZ.
  - **Viewer tools:** measure, set the real scale, and hotspots with English, Hindi and Kannada text,
    narration and camera views.
  - **Exhibit packager:**
    - an offline touch app with an attract loop, idle reset, language switch and WebXR at real size on
      Quest;
    - delivered as one HTML file plus an `openlift-exhibit/1` folder.
  - **Archival package:** a BagIt bag with glTF + PLY, Dublin Core metadata, paradata, SHA-256 and a
    printable report.
  - **Batch digitisation:** a watched folder with one job, package and report per object.
- **Turntable masking.**
  - Photos → splat can remove a plain backdrop (OpenCV) or any background (ISNet on the CPU).
  - Masks go to COLMAP and to training, so only the object is reconstructed.
  - Photos without an EXIF focal length (exported, edited or rendered) share one camera. If COLMAP
    places under 80 % of them, it solves again with other focal-length guesses and keeps the best
    solve. A 36-photo turntable without EXIF went from 5–11 to 36 photos placed.
- **Graphics.**
  - Text → SVG: the local model draws plain SVG, checked and repaired.
  - Image → SVG: VTracer.
  - Both open fully editable in CorelDRAW, Inkscape and Illustrator.
- **Fixed from the 1.2.0 GPU smoke test.**
  - CAD export after TRELLIS.2/TripoSG simplifies to its own STEP budget (a 282,658-facet STEP was
    written before).
  - UniRig's progress bar no longer jumps back.

Full details: [CHANGELOG.md](CHANGELOG.md), [docs/TEST_REPORT.md](docs/TEST_REPORT.md) and the plan for
2.1 onwards in [docs/ROADMAP.md](docs/ROADMAP.md).

## Tested

- **On the CPU here, with the released code:**
  - worker suite;
  - the new adapters run in real environments;
  - the browser tests for the interface, the Viewer tools, exhibits (one file and folder), archives,
    SVG and batch;
  - the baked normal maps checked in three.js;
  - BagIt bags validated with the Library of Congress `bagit` tool;
  - masked turntable captures solved with COLMAP and trained.
- **New engines, run on the CPU here and not yet on a GPU workstation:**
  - Text → CAD / Text → SVG (llama.cpp);
  - background masking;
  - vector tracing.
- To check them on your PC:
  `scripts/gpu_smoke_test.sh textcad mask exhibit archive svg`.

## Licences

OpenLift Studio is GPL-3.0. Every engine and model keeps its own licence, shown in the app and in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). All 2.0 additions are permissive:
- llama.cpp (MIT) with Qwen2.5-Coder (Apache-2.0);
- ONNX Runtime (MIT) with ISNet (Apache-2.0);
- VTracer (MIT/Apache-2.0);
- DracoPy (Apache-2.0);
- the exhibit viewer's three.js and Spark (MIT) and the Noto fonts (OFL).

Unchanged from 1.x: four older engines include parts for non-commercial use only (cadrille weights,
4DGaussians' rasterizer, TRELLIS.2's nvdiffrast, TripoSG's RMBG background remover).
