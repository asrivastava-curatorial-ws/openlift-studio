"""Drive an existing LichtFeld Studio installation in headless mode.

Environment: sfm (only the standard library is needed). LichtFeld Studio is GPL-3.0 and
is used unmodified through its documented CLI:
    LichtFeld-Studio --headless -d <dataset> -o <out> --export ply --iter N --strategy S --max-cap N
Outputs: splat_path (COLMAP coordinates, as LichtFeld writes them)
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import _ol

PROGRESS = re.compile(r"(\d+)/(\d+)\s*\|\s*Loss:\s*([\d.eE+-]+)\s*\|\s*Splats:\s*(\d+)")


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    exe = (spec.get("settings") or {}).get("lichtfeld_path") or ""
    if not exe or not Path(exe).exists():
        _ol.fail("LichtFeld Studio is not configured. Set the path to the LichtFeld-Studio executable in Settings.")
    dataset = Path(spec.outputs.get("dataset_dir") or "")
    if not (dataset / "sparse" / "0").exists():
        _ol.fail("No solved dataset found.")
    iters = int(p.get("iterations") or 30000)
    strategy = p.get("strategy", "mcmc")
    if strategy == "default":
        strategy = "mrnf"
    out = spec.step_dir / "lichtfeld"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    cmd = [exe, "--headless", "-d", dataset, "-o", out, "--export", "ply", "--iter", iters, "--strategy", strategy]
    if strategy == "mcmc":
        cmd += ["--max-cap", int(p.get("max_gaussians") or 1_000_000)]
    if "sh_degree" in p:
        cmd += ["--sh-degree", int(p["sh_degree"])]

    def on_line(line: str, cr: bool) -> None:
        m = PROGRESS.search(line)
        if m:
            cur, tot, loss, splats = int(m.group(1)), int(m.group(2)), float(m.group(3)), int(m.group(4))
            _ol.progress(0.02 + 0.96 * cur / max(tot, 1), f"LichtFeld step {cur}/{tot} · loss {loss:.4f} · {splats:,} splats")

    _ol.run(cmd, cwd=out, on_line=on_line)
    plys = sorted(out.rglob("*.ply"), key=lambda f: f.stat().st_mtime)
    if not plys:
        _ol.fail("LichtFeld finished but no PLY was exported (expected splat_<iter>.ply).")
    final = spec.out_dir() / "scene_lichtfeld.ply"
    shutil.copyfile(plys[-1], final)
    _ol.artifact("splat", final, "Gaussian splat (LichtFeld Studio)", up="COLMAP (-Y)")
    _ol.output("splat_path", str(final))
    _ol.progress(1.0, "LichtFeld training finished")


if __name__ == "__main__":
    main()
