"""2D video/photos → stereo 3D with nagadomi/nunif iw3 (MIT), driven through its own CLI.

Environment: iw3.   Command:  python -m iw3.cli -i <input> -o <dir> --depth-model ... --method ...
Outputs: stereo_outputs (list of files)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import _ol

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    root = spec.src / "nunif"
    if not (root / "iw3").exists():
        _ol.fail("iw3 source is missing; reinstall the backend.")
    out_dir = spec.out_dir("outputs")
    gpu = "-1" if os.environ.get("OPENLIFT_FORCE_CPU") == "1" else "0"
    base = [sys.executable, "-u", "-m", "iw3.cli", "--gpu", gpu, "--yes",
            "--depth-model", p.get("depth_model", "VDA_S"), "--method", p.get("method", "row_flow_v3"),
            "--divergence", str(p.get("divergence", 2.0)), "--convergence", str(p.get("convergence", 0.5)),
            "--max-fps", str(p.get("max_fps", 30)), "--video-codec", p.get("video_codec", "libx264"),
            "--crf", str(p.get("crf", 20))]
    fmt = p.get("output_format", "full_sbs")
    if fmt == "half_sbs":
        base.append("--half-sbs")
    elif fmt == "vr180":
        base.append("--vr180")
    elif fmt == "anaglyph":
        base += ["--anaglyph", "dubois"]
    if p.get("preserve_screen_border", True):
        base.append("--preserve-screen-border")
    for k, v in (p.get("extra_args") or {}).items():  # escape hatch for power users / tests
        base += [f"--{k}"] + ([] if v is True else [str(v)])

    inputs = spec.input_list("media")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    produced: list[Path] = []
    for n, item in enumerate(inputs):
        before = {f for f in out_dir.rglob("*") if f.is_file()}
        span0, span1 = n / len(inputs), (n + 1) / len(inputs)

        def on_line(line: str, cr: bool, s0=span0, s1=span1, name=item.name) -> None:
            frac = _ol.tqdm_fraction(line)
            if frac is not None:
                _ol.progress(s0 + (s1 - s0) * frac, f"{name}: {line.strip()[:120]}")

        _ol.progress(span0, f"Converting {item.name} ({n + 1}/{len(inputs)})")
        _ol.run(base + ["-i", str(item), "-o", str(out_dir)], cwd=root, env=env, on_line=on_line)
        new = sorted(f for f in out_dir.rglob("*") if f.is_file() and f not in before)
        if not new:
            _ol.fail(f"iw3 produced no output for {item.name}")
        for f in new:
            kind = "video" if f.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov", ".avi") else (
                "image" if f.suffix.lower() in IMAGE_EXT else "file")
            _ol.artifact(kind, f, f"{f.name}", stereo=fmt)
        produced += new
    _ol.output("stereo_outputs", [str(f) for f in produced])
    _ol.progress(1.0, f"{len(produced)} stereo file(s) written")


if __name__ == "__main__":
    main()
