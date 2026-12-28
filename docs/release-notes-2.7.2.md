OpenLift Studio 2.7.2 turns **a video of something moving into an animated 3D model**, with Meta's ActionMeshV2.
Updating from 2.7.x keeps every installed engine and weight.

> **Not yet run on a GPU by its maker:** ActionMeshV2's own code was run here with tiny stand-in weights. The engine is
> marked "not yet tested on real hardware". `scripts/gpu_smoke_test.sh animate4d animate4dgs` checks it on your PC.

## Downloads

| File | For |
|---|---|
| `OpenLift.Studio_2.7.2_amd64.deb` | Debian, Ubuntu, Kubuntu: `sudo apt install ./OpenLift.Studio_2.7.2_amd64.deb` |
| `OpenLift.Studio-2.7.2-1.x86_64.rpm` | Fedora, openSUSE |
| `OpenLift.Studio_2.7.2_amd64.AppImage` | any x86_64 Linux: `chmod +x` it and run it |
| `OpenLift.Studio_2.7.2_x64-setup.exe`, `.msi` | Windows 10/11 (ActionMeshV2 itself is Linux only) |
| `openlift-studio-2.7.2-src.tar.gz` | source |

## New in 2.7.2

- **Animation → Video → animated 3D model.** One subject that moves (an animal, a toy, a machine, a character)
  becomes an animated GLB that plays in the Viewer, in exhibits and in game engines.
  - The model is made from the first frame (shape only, or painted by TRELLIS.2), or give your own GLB or OBJ in the
    pose of the first frame: it follows the video and keeps its textures.
  - **Which object** follows a named subject through a busy video (Grounding DINO and SAM 2.1).
  - Optional: **animated Gaussian splats** (4 GB more, and gsplat is compiled when the engine is installed).
- **Animation → Text → animated 3D model:** describe it, and it is painted, filmed with a still camera and animated.
- **Video → Cut a subject out of a video:** a transparent WebM, the subject on green, its mask and PNG frames.
- **Exhibits** play animated models in a loop.

## Good to know

- Engines → *Video → animated 3D model (ActionMeshV2)*: about 12 GB with its default weights, on top of TripoSG,
  whose weights it shares. Linux with an NVIDIA GPU; 16 GB is comfortable, 10 GB works more slowly.
- **Licence:** ActionMeshV2's code and weights are under Meta's FAIR Noncommercial Research License, which also covers
  the animated models it makes: research and non-commercial use, with attribution. Ask Meta before ticketed or sold use.
- A subject that walks across the picture ends up small (one box holds the whole clip): follow it by name, or crop.

Everything in detail: CHANGELOG.md.
