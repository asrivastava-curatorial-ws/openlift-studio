"""Export a trained 4D Gaussian model as a sequence of standard 3DGS PLY frames for playback.

Environment: fourdgs. Uses 4DGaussians' own Scene/GaussianModel loaders and its
utils.render_utils.get_state_at_time() — the same calls as its export_perframe_3DGS.py — but
samples evenly spaced timestamps instead of only the test cameras.
Outputs: sequence_json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import _ol


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    repo = spec.src / "4DGaussians"
    model_dir = Path(spec.outputs["model_dir"])
    cfg_path = Path(spec.outputs["config_path"])
    n = int(p.get("export_frames", 60))
    sh0_only = bool(p.get("sh0_only", True))
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import torch
    from argparse import ArgumentParser
    from arguments import ModelHiddenParams, ModelParams, PipelineParams, get_combined_args
    from scene import Scene
    from gaussian_renderer import GaussianModel
    from utils.render_utils import get_state_at_time

    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    PipelineParams(parser)
    hyper = ModelHiddenParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--configs", type=str)
    sys.argv = ["export", "--model_path", str(model_dir), "--configs", str(cfg_path)]
    args = get_combined_args(parser)
    import mmcv
    from utils.params_utils import merge_hparams
    args = merge_hparams(args, mmcv.Config.fromfile(str(cfg_path)))
    _ol.progress(0.05, "Loading 4D model")
    with torch.no_grad():
        gaussians = GaussianModel(args.sh_degree, hyper.extract(args))
        Scene(model.extract(args), gaussians, load_iteration=-1, shuffle=False)
    out = spec.out_dir() / "frames4d"
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for k, t in enumerate(np.linspace(0.0, 1.0, n)):
        with torch.no_grad():
            means, scales, rots, opac, shs = get_state_at_time(gaussians, SimpleNamespace(time=float(t)))
        shs = shs.detach().float().cpu().numpy()
        name = f"time_{k:05d}.ply"
        _ol.write_ply_gaussians(out / name, means.detach().cpu().numpy(), scales.detach().cpu().numpy(),
                                torch.nn.functional.normalize(rots.detach(), dim=-1).cpu().numpy(),
                                opac.detach().cpu().numpy(), shs[:, :1, :], None if sh0_only else shs[:, 1:, :])
        names.append(name)
        _ol.progress(0.1 + 0.88 * (k + 1) / n, f"Exported frame {k + 1}/{n}")
    fps = float(spec.outputs.get("fps") or 15.0)
    playback_fps = max(1.0, min(30.0, fps * n / max(1, int(p.get("max_frames", n)))))
    seq = out / "sequence.json"
    seq.write_text(json.dumps({"format": "openlift-4dgs-sequence/1", "frames": names, "fps": round(playback_fps, 2),
                               "up": "-Y", "source": "4DGaussians"}, indent=1))
    _ol.artifact("splat4d", seq, f"4D splat ({n} frames)", frames=n, up="-Y")
    _ol.output("sequence_json", str(seq))
    _ol.progress(1.0, f"{n} frames exported")


if __name__ == "__main__":
    main()
