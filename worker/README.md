# openlift-worker

The job worker of [OpenLift Studio](https://github.com/asrivastava-curatorial-ws/openlift-studio):
tool environments (uv), model downloads (Hugging Face), the job queue and the local HTTP API used by
the desktop app. It also works on its own:

```bash
uv run --project . --frozen python -m openlift_worker serve --ui-dir ../ui/dist --open   # browser UI
uv run --project . --frozen python -m openlift_worker pipelines                         # list tools
uv run --project . --frozen python -m openlift_worker run photos_to_splat -i media=/path/to/photos
```

See the main README for details. GPL-3.0-or-later.
