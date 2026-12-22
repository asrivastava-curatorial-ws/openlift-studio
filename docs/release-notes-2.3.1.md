OpenLift Studio 2.3.1 fixes IndicF5's install, the one failure in the 2.3.0 GPU run. Everything else
passed there: Clone a voice, Chatterbox narration in English and Hindi, the voice changer and Text → CAD.

- **IndicF5:** its verification failed with "pyarrow requires NumPy 2.0 or newer". The newest pyarrow needs
  NumPy 2 without declaring it, so pyarrow is now pinned at 25.0.0, the newest that works with IndicF5's
  NumPy 1.26.4.
- **Guard:** the dependency checker now catches this kind of mismatch before release.

| File | For |
|---|---|
| `OpenLift.Studio_2.3.1_amd64.deb` | Debian, Ubuntu, Kubuntu |
| `OpenLift.Studio-2.3.1-1.x86_64.rpm` | Fedora, openSUSE |
| `OpenLift.Studio_2.3.1_amd64.AppImage` | any x86_64 Linux |
| `openlift-studio-2.3.1-src.tar.gz` | source |

Re-run: `scripts/gpu_smoke_test.sh voices`
