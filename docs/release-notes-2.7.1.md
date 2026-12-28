OpenLift Studio 2.7 adds **pictures, video, animated films, body motion and five more ways to 3D**, and makes
**songs and Text → CAD better**. Updating from 2.3.x keeps every installed engine and weight.

> **Not yet run on a GPU by its maker:** the new engines were tested here with their real code but tiny random
> models. They are marked "not yet tested on real hardware" in the app. `scripts/gpu_smoke_test.sh` checks them on
> your PC.

## Downloads

| File | For |
|---|---|
| `OpenLift.Studio_2.7.1_amd64.deb` | Debian, Ubuntu, Kubuntu: `sudo apt install ./OpenLift.Studio_2.7.1_amd64.deb` |
| `OpenLift.Studio-2.7.1-1.x86_64.rpm` | Fedora, openSUSE |
| `OpenLift.Studio_2.7.1_amd64.AppImage` | any x86_64 Linux: `chmod +x` it and run it |
| `OpenLift.Studio_2.7.1_x64-setup.exe`, `.msi` | Windows 10/11 |
| `openlift-studio-2.7.1-src.tar.gz` | source |

## New in 2.7.1

- **Several pictures:** Pixal3D takes up to four views of one object; Text → CAD takes up to four photos or drawings;
  Text or picture → Video takes up to three pictures of things to show.
- **The GPU smoke test shows progress** while each job runs, and Text → CAD no longer runs for very long.
- Pixal3D's download size corrected (24 GB, plus 22 GB for the optional multi-view weights).

## New in 2.7

- **Better songs and parts.** Engines → *Local language model* → Gemma 4 12B (7.9 GB) or Qwen3.6 35B (21.7 GB, 16 GB
  GPU and 32 GB RAM). For songs also *XL SFT* and the *4B planner* in ACE-Step.
  - **✨ Improve now** (optional) turns a short idea into full lyrics and a style note, or into a complete part
    specification; you can change it before anything is made. It is off until you use it.
  - Song versions are ranked by how clearly they are sung.
  - Text → CAD measures the finished part, compares it with your description, sends mistakes back, and keeps the
    best attempt.
- **Image Studio:** Text → Image, Edit by instruction, Change part of a picture (paint it or name it), Cut out,
  Enlarge.
- **Video:** Text or picture → Video (2–15 s), Enlarge and sharpen video.
- **Animation:** Story → Animated film, Text → Body motion, Video → Body motion, Motion → Character.
- **3D:** Pixal3D (true to the photo), Hunyuan3D 2.1 (clean closed shapes), PartCrafter (separate parts), Text → 3D
  model, and 360° picture or words → a 3D place you can stand in with a Quest.

## Good to know

- Pictures and video need the *Image and video studio* engine: about 26 GB with its default models. Video, Qwen-Image
  and Z-Image are separate downloads in its list.
- Photos that show a face are not redrawn or animated. Removing, cutting out and enlarging work on every photo.
- Hunyuan3D 2.1 and HunyuanVideo 1.5 are optional and not licensed in the EU, the UK and South Korea.
- **Licence correction:** TripoSG uses `diso` (CC BY-NC 4.0), so its results are for non-commercial use. PartCrafter and
  TripoSplat are MIT.

Everything in detail: CHANGELOG.md.
