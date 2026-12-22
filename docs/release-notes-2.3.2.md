OpenLift Studio 2.3.2 lets IndicF5 (cloned voices in 11 Indian languages) speak offline.

IndicF5's model code fetched its vocoder and its own files from the Hub while loading:

- **The vocoder** (Vocos, MIT, 54 MB) is now part of IndicF5's download.
- **Its own files:** those calls are now answered from the files already on disk.

| File | For |
|---|---|
| `OpenLift.Studio_2.3.2_amd64.deb` | Debian, Ubuntu, Kubuntu |
| `OpenLift.Studio-2.3.2-1.x86_64.rpm` | Fedora, openSUSE |
| `OpenLift.Studio_2.3.2_amd64.AppImage` | any x86_64 Linux |
| `openlift-studio-2.3.2-src.tar.gz` | source |

To re-run the test, use `scripts/gpu_smoke_test.sh voices`. It downloads the vocoder; nothing is reinstalled.
