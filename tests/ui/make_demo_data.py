"""Build a demo data folder for the UI test from an integration-test data folder.

    python tests/ui/make_demo_data.py <integration data dir> <demo dir> [--godot <game package dir>]

Copies the finished jobs (photos → splat with mesh/CAD/Unity outputs, mesh → CAD, stereo), rewrites
their paths, and adds a synthetic 12-frame 4D splat job built from the trained splat (and,
optionally, a Godot game-export job) so every viewer mode has something to show.
Run it with a Python that has numpy (any backend environment).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adapters"))
import _ol  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("dest")
    ap.add_argument("--godot", help="folder with a Godot package from game_export (mesh.glb inside)")
    a = ap.parse_args()
    src, root = Path(a.source).resolve(), Path(a.dest).resolve()
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(src, root, symlinks=True)
    for jf in root.glob("jobs/*/job.json"):
        jf.write_text(jf.read_text().replace(str(src), str(root)))

    splat_job = next(root.glob("jobs/*photos_to_splat*"))
    g = _ol.read_ply_gaussians(splat_job / "outputs" / "scene.ply")
    now = time.time()
    step = {"id": "export", "title": "Export 4D frames", "backend": "fourdgs", "adapter": "fourdgs_export", "params": {},
            "weight": 1, "internal": None, "models": [], "status": "succeeded", "progress": 1.0,
            "message": "12 frames exported", "started": now - 5, "ended": now, "metrics": {"frames": 12}, "error": None}

    jid = "20261202-230000-video_to_4d-demo01"
    jd = root / "jobs" / jid
    out = jd / "outputs" / "frames4d"
    out.mkdir(parents=True)
    means, names = g["means"], []
    for k in range(12):
        ang = 0.35 * np.sin(2 * np.pi * k / 12) * np.exp(-np.linalg.norm(means, axis=1))
        c, s = np.cos(ang), np.sin(ang)
        m = means.copy()
        m[:, 0] = c * means[:, 0] + s * means[:, 2]
        m[:, 2] = -s * means[:, 0] + c * means[:, 2]
        m[:, 1:] *= -1  # store COLMAP-style (−Y up) so the viewer's up-axis handling is exercised
        name = f"time_{k:05d}.ply"
        _ol.write_ply_gaussians(out / name, m, g["scales"], g["quats"], g["opacities"], g["sh0"], g.get("shN"))
        names.append(name)
    (out / "sequence.json").write_text(json.dumps({"format": "openlift-4dgs-sequence/1", "frames": names, "fps": 8,
                                                   "up": "-Y", "source": "synthetic test"}, indent=1))
    job = {"id": jid, "kind": "pipeline", "pipeline": "video_to_4d", "title": "Video → 4D splat · synthetic",
           "inputs": {}, "params": {}, "steps": [step], "job_dir": str(jd), "status": "succeeded", "progress": 1.0,
           "message": "Done", "created": now - 5, "started": now - 5, "ended": now, "error": None,
           "artifacts": [{"kind": "splat4d", "path": str(out / "sequence.json"), "label": "4D splat (12 frames)",
                          "frames": 12, "up": "-Y", "step": "export"}], "outputs": {}, "warnings": []}
    (jd / "job.json").write_text(json.dumps(job, indent=1))
    (jd / "log.txt").write_text("synthetic demo job\n")

    if a.godot:
        jid2 = "20261202-230100-game_ready-demo02"
        jd2 = root / "jobs" / jid2
        shutil.copytree(a.godot, jd2 / "game" / "mesh")
        glb = jd2 / "game" / "mesh" / "mesh.glb"
        job2 = dict(job, id=jid2, pipeline="game_ready", title="Game-ready asset · Godot demo", job_dir=str(jd2),
                    steps=[dict(step, id="game", title="Game-ready export", backend="cad", adapter="game_export",
                                message="Godot package ready", metrics={})],
                    created=now - 3, started=now - 3,
                    artifacts=[{"kind": "mesh", "path": str(glb), "label": "Game asset for Godot (hulls)", "up": "+Y",
                                "step": "game"},
                               {"kind": "folder", "path": str(glb.parent), "label": "Godot package folder", "step": "game"}])
        (jd2 / "job.json").write_text(json.dumps(job2, indent=1))
        (jd2 / "log.txt").write_text("synthetic demo job\n")
    print(f"demo data ready: {root}")


if __name__ == "__main__":
    main()
