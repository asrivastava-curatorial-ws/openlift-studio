"""Tiny random-weight PartCrafter and Hunyuan3D 2.1 in the layout of the real downloads, built with their own code.

    python make_tiny_shapes.py <out folder> <PartCrafter source> <Hunyuan3D-2.1 source>
"""
import sys
import types
from pathlib import Path

import torch

out, pc, hy = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
torch.manual_seed(0)
stub = types.ModuleType("torch_cluster")
stub.fps = None
sys.modules["torch_cluster"] = stub

sys.path.insert(0, pc)
from src.models.autoencoders import TripoSGVAEModel  # noqa: E402
from src.models.transformers import PartCrafterDiTModel  # noqa: E402
from src.pipelines.pipeline_partcrafter import PartCrafterPipeline  # noqa: E402
from src.schedulers import RectifiedFlowScheduler  # noqa: E402
from transformers import BitImageProcessor, Dinov2Config, Dinov2Model  # noqa: E402

dino = Dinov2Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, image_size=518, patch_size=14)
PartCrafterPipeline(
    vae=TripoSGVAEModel(latent_channels=8, num_attention_heads=2, width_encoder=32, width_decoder=32, num_layers_encoder=1, num_layers_decoder=1),
    transformer=PartCrafterDiTModel(num_attention_heads=2, width=32, in_channels=8, num_layers=3, cross_attention_dim=32,
                                    global_attn_block_ids=[1]),
    scheduler=RectifiedFlowScheduler(num_train_timesteps=1000, shift=1.0), image_encoder_dinov2=Dinov2Model(dino),
    feature_extractor_dinov2=BitImageProcessor(size={"shortest_edge": 256}, crop_size={"height": 224, "width": 224})
    ).save_pretrained(out / "partcrafter")
print("written: partcrafter")

sys.path.insert(0, hy + "/hy3dshape")
import yaml  # noqa: E402
cfg = {
    "model": {"target": "hy3dshape.models.denoisers.hunyuandit.HunYuanDiTPlain",
              "params": {"input_size": 32, "in_channels": 8, "hidden_size": 32, "context_dim": 32, "depth": 3, "num_heads": 2,
                         "qk_norm": True, "text_len": 1370, "with_decoupled_ca": False, "use_attention_pooling": False, "qk_norm_type": "rms",
                         "qkv_bias": False, "use_pos_emb": False, "num_moe_layers": 1, "num_experts": 2, "moe_top_k": 1}},
    "vae": {"target": "hy3dshape.models.autoencoders.ShapeVAE",
            "params": {"num_latents": 32, "embed_dim": 8, "num_freqs": 8, "include_pi": False, "heads": 2, "width": 32, "num_encoder_layers": 1,
                       "num_decoder_layers": 1, "qkv_bias": False, "qk_norm": True, "scale_factor": 1.0, "geo_decoder_mlp_expand_ratio": 1,
                       "geo_decoder_downsample_ratio": 1, "geo_decoder_ln_post": True, "point_feats": 4, "pc_size": 512, "pc_sharpedge_size": 0}},
    "conditioner": {"target": "hy3dshape.models.conditioner.SingleImageEncoder",
                    "params": {"main_image_encoder": {"type": "DinoImageEncoder", "kwargs": {
                        "config": {k: v for k, v in dino.to_dict().items() if isinstance(v, (int, float, str, bool, list))},
                        "image_size": 518, "use_cls_token": True}}}},
    "scheduler": {"target": "hy3dshape.schedulers.FlowMatchEulerDiscreteScheduler", "params": {"num_train_timesteps": 1000}},
    "image_processor": {"target": "hy3dshape.preprocessors.ImageProcessorV2", "params": {"size": 512}},
    "pipeline": {"target": "hy3dshape.pipelines.Hunyuan3DDiTFlowMatchingPipeline"},
}
from hy3dshape.utils import instantiate_from_config  # noqa: E402
d = out / "hunyuan3d" / "hunyuan3d-dit-v2-1"
d.mkdir(parents=True, exist_ok=True)
(d / "config.yaml").write_text(yaml.safe_dump(cfg))
parts = {k: instantiate_from_config(cfg[k]).state_dict() for k in ("model", "vae", "conditioner")}
torch.save(parts, d / "model.fp16.ckpt")
print("written: hunyuan3d")
