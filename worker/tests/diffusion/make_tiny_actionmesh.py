"""Tiny random-weight ActionMeshV2 in the layout of the real downloads, built with its own classes: the motion
diffusion model and the mesh decoupler and coupler (facebook/ActionMeshV2), DINOv2 (facebook/dinov2-large) and the
TripoSG VAE (VAST-AI/TripoSG, vae/ only: animating your own mesh never runs the image-to-3D model).

    python make_tiny_actionmesh.py <out folder> <ActionMeshV2 source> <TripoSG source>
"""
import json
import sys
from pathlib import Path

import torch

out, am, tsg = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path[:0] = [am, tsg]
torch.manual_seed(0)
from actionmeshv2.models.factorization import Coupler, Decoupler  # noqa: E402
from actionmeshv2.models.motion_diffusion import MotionDiffusionModel  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import BitImageProcessor, Dinov2Config, Dinov2Model  # noqa: E402
from triposg.models.autoencoders import TripoSGVAEModel  # noqa: E402

LATENT = 8                     # the real models use 64; the sizes only have to agree with each other


def save(cls, folder: Path, **config) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config))
    save_file({k: v.contiguous() for k, v in cls(**config).state_dict().items()}, folder / "model.safetensors")


w = out / "actionmesh"
(w / "config.json").parent.mkdir(parents=True, exist_ok=True)
(w / "config.json").write_text("{}")
save(MotionDiffusionModel, w / "motion_diffusion_model", num_layers=2, width=32, num_heads=2, video_dim=32, identity_dim=LATENT)
small = {"hidden_dim": 32, "depth": 1, "stream_depth": 1, "num_heads": 2}
for rep in ("mesh", "gaussians"):
    save(Decoupler, w / rep / "decoupler", latent_dim=LATENT, identity_dim=LATENT, **small)
    save(Coupler, w / rep / "coupler", identity_dim=LATENT, latent_dim=LATENT, **small)

Dinov2Model(Dinov2Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64, image_size=518,
                         patch_size=14)).save_pretrained(out / "dinov2")
BitImageProcessor(size={"shortest_edge": 64}, crop_size={"height": 56, "width": 56}, do_convert_rgb=True,
                  image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225]).save_pretrained(out / "dinov2")

TripoSGVAEModel(latent_channels=LATENT, num_attention_heads=2, width_encoder=32, width_decoder=32, num_layers_encoder=1,
                num_layers_decoder=1).save_pretrained(out / "triposg-vae" / "vae")
print("written: actionmesh, dinov2, triposg-vae")
