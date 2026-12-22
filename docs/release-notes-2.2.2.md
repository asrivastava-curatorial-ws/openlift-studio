OpenLift Studio 2.2.2 fixes the last two failures from the 2.2.1 GPU run. Updating keeps every installed
engine and weight; nothing is reinstalled.

## Downloads

| File | For |
|---|---|
| `OpenLift.Studio_2.2.2_amd64.deb` | Debian, Ubuntu, Kubuntu: `sudo apt install ./OpenLift.Studio_2.2.2_amd64.deb` |
| `OpenLift.Studio-2.2.2-1.x86_64.rpm` | Fedora, openSUSE |
| `OpenLift.Studio_2.2.2_amd64.AppImage` | any x86_64 Linux: `chmod +x` it and run it |
| `openlift-studio-2.2.2-src.tar.gz` | source |

## Fixed

| Symptom in 2.2.1 | Cause | 2.2.2 |
|---|---|---|
| Songs → House style: "Training finished without saving the style (no final adapter)" | ACE-Step's trainer asks "Start training? [Y/n]" unless given `--yes`. It read empty input, printed "Aborted." and exited 0 | `--yes --plain` are passed (before `fixed`, as its parser requires). The trainer's own `[FAIL]` lines are now reported even when it exits 0 |
| Text → CAD (7B): "Chamfer requires that edges be selected", four times | The model called `.chamfer()` with no edges selected | A new rule and a worked example cover edge selection, and fix requests carry targeted hints for six common CadQuery errors. If every attempt still fails, the part is built without the fillets or chamfers that cannot be made, with a warning, and `part.py` lists their lines |

## Re-run

```bash
scripts/gpu_smoke_test.sh textcad style
```

Full list of changes: [CHANGELOG.md](../CHANGELOG.md).
