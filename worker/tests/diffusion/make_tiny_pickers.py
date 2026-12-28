"""Tiny random-weight Grounding DINO and SAM 2.1 in the layout of the real downloads (see make_tiny_models.py): sam2 for
pictures, sam2video for videos (facebook/sam2.1-hiera-large is a Sam2VideoModel checkpoint with both processors).

    python make_tiny_pickers.py <out folder>
"""
import sys
from pathlib import Path

import torch
from transformers import (BertConfig, BertTokenizerFast, GroundingDinoConfig, GroundingDinoForObjectDetection,
                          GroundingDinoImageProcessor, GroundingDinoProcessor, Sam2Config, Sam2HieraDetConfig,
                          Sam2MaskDecoderConfig, Sam2Model, Sam2Processor, Sam2PromptEncoderConfig, Sam2VisionConfig,
                          SwinConfig)

out = Path(sys.argv[1])
torch.manual_seed(0)

d = out / "dino"
d.mkdir(parents=True, exist_ok=True)
words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", "?"] + [c for c in "abcdefghijklmnopqrstuvwxyz"] + [
    f"##{c}" for c in "abcdefghijklmnopqrstuvwxyz"]
(d / "vocab.txt").write_text("\n".join(words) + "\n")
tok = BertTokenizerFast(vocab=str(d / "vocab.txt"))
cfg = GroundingDinoConfig(
    backbone_config=SwinConfig(image_size=224, embed_dim=16, depths=[1, 1, 1, 1], num_heads=[1, 1, 2, 2], window_size=7,
                               out_features=["stage2", "stage3", "stage4"]),
    text_config=BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=32, max_position_embeddings=512),
    d_model=32, encoder_layers=1, encoder_ffn_dim=32, encoder_attention_heads=4, decoder_layers=2, decoder_ffn_dim=32,
    decoder_attention_heads=4, num_queries=20, max_text_len=256)
GroundingDinoForObjectDetection(cfg).save_pretrained(d)
GroundingDinoProcessor(GroundingDinoImageProcessor(size={"shortest_edge": 224, "longest_edge": 320}), tok).save_pretrained(d)

s = out / "sam2"
hiera = Sam2HieraDetConfig(hidden_size=12, num_attention_heads=1, blocks_per_stage=[1, 2, 7, 2],
                           embed_dim_per_stage=[12, 24, 48, 96], num_attention_heads_per_stage=[1, 2, 4, 8],
                           image_size=[1024, 1024], window_size_per_stage=[8, 4, 14, 7], global_attention_blocks=[5, 7, 9])
Sam2Model(Sam2Config(
    vision_config=Sam2VisionConfig(backbone_config=hiera, backbone_channel_list=[96, 48, 24, 12], fpn_hidden_size=32,
                                   backbone_feature_sizes=[[256, 256], [128, 128], [64, 64]]),
    prompt_encoder_config=Sam2PromptEncoderConfig(hidden_size=32, image_size=1024),
    mask_decoder_config=Sam2MaskDecoderConfig(hidden_size=32, mlp_dim=32, iou_head_hidden_dim=32, num_attention_heads=2))
    ).save_pretrained(s)
from transformers.models.sam2.image_processing_sam2 import Sam2ImageProcessor  # noqa: E402
Sam2Processor(Sam2ImageProcessor()).save_pretrained(s)

from transformers import Sam2VideoConfig, Sam2VideoModel, Sam2VideoProcessor  # noqa: E402
from transformers.models.sam2_video.video_processing_sam2_video import Sam2VideoVideoProcessor  # noqa: E402
v = out / "sam2video"
Sam2VideoModel(Sam2VideoConfig(      # the memory parts keep the real widths, which they need to fit together
    vision_config=Sam2VisionConfig(backbone_config=hiera, backbone_channel_list=[96, 48, 24, 12], fpn_hidden_size=256,
                                   backbone_feature_sizes=[[256, 256], [128, 128], [64, 64]]),
    prompt_encoder_config=Sam2PromptEncoderConfig(hidden_size=256, image_size=1024),
    mask_decoder_config=Sam2MaskDecoderConfig(hidden_size=256, mlp_dim=32, iou_head_hidden_dim=32, num_attention_heads=2),
    memory_attention_hidden_size=256, memory_attention_num_layers=1, memory_attention_num_attention_heads=1,
    memory_attention_feed_forward_hidden_size=64, memory_encoder_hidden_size=256, mask_downsampler_embed_dim=256,
    memory_fuser_embed_dim=256, memory_fuser_intermediate_dim=64)).save_pretrained(v)
Sam2VideoProcessor(Sam2ImageProcessor(), Sam2VideoVideoProcessor()).save_pretrained(v)
print("written: dino, sam2, sam2video")
