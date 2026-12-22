OpenLift Studio 2.2.3 makes Text → CAD repair wrong CadQuery arguments, and adds **Jobs → Clean up**.

## Downloads

| File | For |
|---|---|
| `OpenLift.Studio_2.2.3_amd64.deb` | Debian, Ubuntu, Kubuntu: `sudo apt install ./OpenLift.Studio_2.2.3_amd64.deb` |
| `OpenLift.Studio-2.2.3-1.x86_64.rpm` | Fedora, openSUSE |
| `OpenLift.Studio_2.2.3_amd64.AppImage` | any x86_64 Linux: `chmod +x` it and run it |
| `openlift-studio-2.2.3-src.tar.gz` | source |

## What changed

- **Text → CAD.**
  - The model gets the exact CadQuery methods and argument names, and errors from wrong arguments show
    the method's real parameters.
  - As a last resort, OpenLift drops arguments that don't exist, as well as fillets and chamfers that
    can't be built.
  - This fixes the 2.2.2 failure, "workplane() got an unexpected keyword argument 'centered'".
- **Jobs → Clean up.**
  - Delete failed, cancelled and interrupted jobs, or finished jobs older than 7, 30 or 90 days.
  - You see the count and size first, and confirm before anything is deleted.
  - Running jobs and House style jobs are never deleted, and links to your own files are not followed.
  - A **Failed (n)** filter lists them first.

Re-run: `scripts/gpu_smoke_test.sh textcad`

Full list of changes: [CHANGELOG.md](../CHANGELOG.md).
