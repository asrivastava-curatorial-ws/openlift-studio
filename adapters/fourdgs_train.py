"""Train 4D Gaussians with hustvl/4DGaussians (CVPR 2024), using its own train.py unmodified.

Environment: fourdgs. The config is generated from the repo's own default config for the
chosen capture type, with only the iteration counts changed.
Outputs: model_dir, config_path
"""

from __future__ import annotations

import ast
import re
import socket
import sys
from pathlib import Path

import _ol

PRESETS = {"fast": (3000, 7000), "standard": (3000, 14000)}
TQDM = re.compile(r"Training progress:\s*(\d+)%.*?(\d+)/(\d+)")


def load_config(path: Path) -> dict:
    """Read a 4DGaussians python config (assignments of dict(...) literals) without executing it."""
    tree = ast.parse(path.read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(path), "eval"), {"dict": dict})
    return out


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    repo = spec.src / "4DGaussians"
    data = Path(spec.outputs.get("dataset_dir") or "")
    mode = spec.outputs.get("mode", "multiview")
    if not data.exists():
        _ol.fail("4D dataset missing (prepare step).")
    base_cfg = repo / "arguments" / ("multipleview" if mode == "multiview" else "hypernerf") / "default.py"
    cfg = load_config(base_cfg)
    coarse, fine = PRESETS.get(p.get("quality", "standard"), PRESETS["standard"])
    opt = dict(cfg.get("OptimizationParams", {}))
    opt["coarse_iterations"] = coarse
    opt["iterations"] = fine
    opt["densify_until_iter"] = min(int(opt.get("densify_until_iter", 10000)), int(fine * 0.7))
    cfg["OptimizationParams"] = opt
    cfg_path = spec.step_dir / "openlift_config.py"
    cfg_path.write_text("".join(f"{k} = {v!r}\n" for k, v in cfg.items()))
    model_dir = spec.step_dir / "model"
    cmd = [sys.executable, "-u", "train.py", "-s", str(data), "--model_path", str(model_dir), "--expname", "openlift",
           "--configs", str(cfg_path), "--port", str(free_port()), "--save_iterations", str(fine),
           "--test_iterations", str(fine)]
    phase = {"name": "coarse"}
    total_iters = coarse + fine

    def on_line(line: str, cr: bool) -> None:
        m = TQDM.search(line)
        if not m:
            return
        done, tot = int(m.group(2)), int(m.group(3))
        if tot == fine and fine != coarse:
            phase["name"] = "fine"
        if phase["name"] == "coarse":
            frac = done / total_iters
            label = f"Coarse stage {done}/{tot}"
        else:
            frac = (coarse + done) / total_iters
            label = f"Deformation stage {done}/{tot}"
        _ol.progress(0.01 + 0.98 * min(frac, 1.0), label)

    _ol.progress(0.01, f"Training 4D Gaussians ({mode}, {coarse}+{fine} iterations)")
    _ol.run(cmd, cwd=repo, on_line=on_line)
    pc = sorted((model_dir / "point_cloud").glob("iteration_*"), key=lambda d: int(d.name.split("_")[-1]))
    if not pc:
        _ol.fail("Training finished without saving a model.")
    _ol.output("model_dir", str(model_dir))
    _ol.output("config_path", str(cfg_path))
    _ol.progress(1.0, "4D model trained")


if __name__ == "__main__":
    main()
