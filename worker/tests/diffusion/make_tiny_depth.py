"""A small random MoGe-2 in the layout of the real download, built with its own code.

    python make_tiny_depth.py <out folder> <MoGe source> <utils3d-moge source>
"""
import sys
from pathlib import Path

import torch

out = Path(sys.argv[1]) / "moge2"
sys.path[:0] = sys.argv[2:4]
from moge.model.v2 import MoGeModel  # noqa: E402

torch.manual_seed(0)
dims = [32, 16, 16, 8, 8]


def head(n):
    return {"dim_in": dims, "dim_out": [None] * 4 + [n], "dim_res_blocks": dims, "num_res_blocks": [0, 1, 1, 1, 0], "res_block_in_norm": "none",
            "res_block_hidden_norm": "none", "resamplers": ["conv_transpose"] * 3 + ["bilinear"]}


cfg = {"encoder": {"backbone": "dinov2_vits14", "intermediate_layers": [2, 5, 8, 11], "dim_out": 32},
       "neck": {**head(None), "dim_in": [34, 2, 2, 2, 2], "dim_out": None}, "points_head": head(3), "normal_head": head(3), "mask_head": head(1),
       "scale_head": {"dims": [384, 32, 1]}, "remap_output": "exp", "num_tokens_range": [200, 400]}
net = MoGeModel(**cfg)
with torch.no_grad():                         # everything visible, about two metres away
    for name, w in net.named_parameters():
        if name.startswith("mask_head") and name.endswith("bias"):
            w.fill_(3.0)
out.mkdir(parents=True, exist_ok=True)
torch.save({"model_config": cfg, "model": net.state_dict()}, out / "model.pt")
print("written: moge2")
