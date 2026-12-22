OpenLift Studio 2.3.0 adds **My voices**: voice cloning that runs entirely on your PC, with consent built in.
Updating from 2.2.x keeps every installed engine and weight.

## Downloads

| File | For |
|---|---|
| `OpenLift.Studio_2.3.0_amd64.deb` | Debian, Ubuntu, Kubuntu: `sudo apt install ./OpenLift.Studio_2.3.0_amd64.deb` |
| `OpenLift.Studio-2.3.0-1.x86_64.rpm` | Fedora, openSUSE |
| `OpenLift.Studio_2.3.0_amd64.AppImage` | any x86_64 Linux: `chmod +x` it and run it |
| `openlift-studio-2.3.0-src.tar.gz` | source |

## New

| Tool | What it does | Engine |
|---|---|---|
| **Voice → Clone a voice** | Makes one of My voices from 10–60 s of one person speaking. It keeps the clearest 6–15 s and its exact transcript, with the speaker's consent | Whisper |
| **Text → Narration → My voice (cloned)** | Reads any script in that voice, with captions | Chatterbox Multilingual V3 (23 languages, MIT) or IndicF5 (11 Indian languages, MIT weights, gated) |
| **Speech → Another voice** | Re-speaks a recording or a video's speech in one of your voices. Timing stays, and the background music and sounds can stay too | Chatterbox voice conversion, Demucs |

**Consent and provenance.**
- Cloning needs "this is my own voice", or "the speaker agreed" plus their name.
- Everything made in a cloned voice carries an inaudible PerTh watermark (Resemble AI), with a
  `.voice.json` naming the voice, the speaker and their consent.

## Before the first run

- Engines → **Chatterbox**: install it (about 9 GB with its 3.3 GB of weights).
- Engines → **IndicF5**: accept AI4Bharat's conditions at <https://huggingface.co/ai4bharat/IndicF5>
  with the same Hugging Face account as Parler, then install it.

Run the new smoke-test case:

```bash
scripts/gpu_smoke_test.sh voices
```

Full list of changes: [CHANGELOG.md](../CHANGELOG.md).
